//! Matrix geometry and pure round-by-round (RBR) strict-Johnson parameter planning (§4–§5).
//!
//! Aligns with:
//! - Theorem 4.1 eq. `(4.3)`: binary QA distance failure probability `eps_setup`.
//! - Eq. `(5.1)`: strict Johnson inequality `(n - e)^2 > n(n - d)` and exact list bound `L`.
//! - Theorem 5.1 eq. `(5.2)`: OOD uniqueness bound `eps_ood` (row OOD `t = 2` & full-table `t' = 2`).
//! - Theorem 5.1 eq. `(5.3)`: virtual row folding correlated agreement bound `eps_fold` (`t_fold = 4`).
//! - Theorem 5.2 & Theorem 5.3: outer without-replacement and inner independent with-replacement
//!   query counts and round-by-round soundness budgets.

use core::fmt;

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
            return Err(InvalidParameters("outer_fold_tags must be at least 1 when log_rows > 0"));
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

/// Pure round-by-round (RBR) outer QA code proximity budget over `F_{2^128}` (Theorem 5.1 & 5.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProximityBudget {
    log_rows: usize,
    log_cols: usize,
    inv_rate: usize,
    pub(crate) distance: f64,
    pub(crate) abs_distance: usize,
    pub(crate) radius: usize,
    pub(crate) list_bound: usize,
    pub(crate) outer_tags: usize,
    pub(crate) outer_fold_tags: usize,
    pub(crate) queries: usize,
    pub(crate) theta: f64,
    pub(crate) ood_bits: f64,
    pub(crate) init_comb_bits: f64,
    pub(crate) fold_round_bits: f64,
    pub(crate) sampling_round_bits: f64,
    pub(crate) outer_rbr_bits: f64,
    pub(crate) distance_failure_bits: f64,
}

impl ProximityBudget {
    pub const fn distance(self) -> f64 {
        self.distance
    }
    pub const fn abs_distance(self) -> usize {
        self.abs_distance
    }
    pub const fn radius(self) -> usize {
        self.radius
    }
    pub const fn list_bound(self) -> usize {
        self.list_bound
    }
    pub const fn outer_tags(self) -> usize {
        self.outer_tags
    }
    pub const fn outer_fold_tags(self) -> usize {
        self.outer_fold_tags
    }
    pub const fn queries(self) -> usize {
        self.queries
    }
    pub const fn theta(self) -> f64 {
        self.theta
    }
    pub const fn ood_bits(self) -> f64 {
        self.ood_bits
    }
    pub const fn init_comb_bits(self) -> f64 {
        self.init_comb_bits
    }
    pub const fn fold_round_bits(self) -> f64 {
        self.fold_round_bits
    }
    pub const fn sampling_round_bits(self) -> f64 {
        self.sampling_round_bits
    }
    pub const fn outer_rbr_bits(self) -> f64 {
        self.outer_rbr_bits
    }
    pub const fn distance_failure_bits(self) -> f64 {
        self.distance_failure_bits
    }

    pub(crate) const fn matches_geometry(self, params: PcsParams) -> bool {
        self.log_rows == params.log_rows()
            && self.log_cols == params.log_cols()
            && self.inv_rate == params.inv_rate()
            && self.outer_tags == params.num_outer_tags()
            && self.outer_fold_tags == params.outer_fold_tags()
    }

    /// Derive outer QA code parameters under the paper's pure RBR soundness criterion
    /// (`t = 2`, `t_fold = 4`, strict Johnson eq. `(5.1)`, Theorem 5.1–5.2).
    pub fn derive(
        log_rows: usize,
        log_cols: usize,
        inv_rate: usize,
        mode: JohnsonRadiusMode,
        rbr_bits: usize,
        explicit_distance: Option<f64>,
    ) -> Result<Self, CastorError> {
        Self::derive_with_tags(
            log_rows,
            log_cols,
            inv_rate,
            mode,
            rbr_bits,
            explicit_distance,
            2,
            4,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn derive_with_tags(
        log_rows: usize,
        log_cols: usize,
        inv_rate: usize,
        mode: JohnsonRadiusMode,
        rbr_bits: usize,
        explicit_distance: Option<f64>,
        outer_tags: usize,
        outer_fold_tags: usize,
    ) -> Result<Self, CastorError> {
        use CastorError::InvalidParameters;

        if !(2..48).contains(&log_cols)
            || !matches!(inv_rate, 2 | 4)
            || !(1..128).contains(&rbr_bits)
            || outer_tags == 0
            || (log_rows > 0 && outer_fold_tags == 0)
        {
            return Err(InvalidParameters(
                "unsupported matrix size, inverse rate, tag counts, or RBR target",
            ));
        }
        let ell = log_rows
            .checked_add(log_cols)
            .ok_or(InvalidParameters("matrix dimension overflows usize"))?;
        let geometry = PcsParams::new(
            ell,
            log_rows,
            inv_rate.ilog2() as usize,
            1,
            outer_tags,
            outer_fold_tags,
            0,
        )?;
        let k = geometry.cols();
        let length = geometry.encoded_cols();
        let target = rbr_bits as f64;

        let (distance, abs_distance, distance_failure_bits) = if let Some(delta) = explicit_distance
        {
            if !(0.0 < delta && delta < 1.0) {
                return Err(InvalidParameters("explicit distance must lie in (0, 1)"));
            }
            let fail_bits = qa_distance_failure_bits(k, inv_rate, 128, delta)?;
            if fail_bits <= target {
                return Err(InvalidParameters(
                    "QA distance bound misses the requested RBR budget",
                ));
            }
            let d0 = (delta * length as f64).ceil() as usize;
            if d0 >= length {
                return Err(InvalidParameters(
                    "QA distance must be below the code length",
                ));
            }
            (delta, d0, fail_bits)
        } else {
            qa_max_certified_distance_witness(k, inv_rate, target)?
        };

        let eval_radius = |e: usize| -> Result<(usize, f64, f64, f64, f64), CastorError> {
            let l = johnson_list_bound(length, abs_distance, e)?;
            let ood = ood_collision_bits(l, log_cols, outer_tags);
            let init_comb = (128.0 - (2.0 * l as f64).log2()).max(0.0);
            let (fold_bits, theta) = if log_rows == 0 {
                (f64::INFINITY, (-128.0_f64).exp2())
            } else {
                // Worst half-table dimension is round 0 (`D_0 = log_rows - 1 + log_cols = ell - 1`).
                fold_round_bits(l, e, ell - 1, outer_fold_tags)
            };
            Ok((l, ood, init_comb, fold_bits, theta))
        };

        let max_e = johnson_max_radius(length, abs_distance);
        let radius = match mode {
            JohnsonRadiusMode::Explicit(e) => e,
            JohnsonRadiusMode::Interior => {
                let j_delta = 1.0 - (1.0 - distance).sqrt();
                let target_gamma = (j_delta - 0.001).max(0.0);
                let mut e = ((target_gamma * length as f64).floor() as usize).min(max_e);
                let (_, ood, init, fb, _) = eval_radius(e)?;
                if ood.min(init).min(fb) < target {
                    e = find_max_feasible_radius(e, target, &eval_radius)?;
                }
                e
            }
            JohnsonRadiusMode::Endpoint => {
                let (_, ood, init, fb, _) = eval_radius(max_e)?;
                if ood.min(init).min(fb) >= target {
                    max_e
                } else {
                    find_max_feasible_radius(max_e, target, &eval_radius)?
                }
            }
        };

        let (list_bound, ood_bits, init_comb_bits, fold_round_bits, theta) = eval_radius(radius)?;
        let queries = min_without_replacement_queries(length, radius, target);
        let sampling_round_bits = without_replacement_error_bits(length, radius + 1, queries);

        let outer_rbr_bits = init_comb_bits
            .min(fold_round_bits)
            .min(sampling_round_bits);

        Ok(Self {
            log_rows,
            log_cols,
            inv_rate,
            distance,
            abs_distance,
            radius,
            list_bound,
            outer_tags,
            outer_fold_tags,
            queries,
            theta,
            ood_bits,
            init_comb_bits,
            fold_round_bits,
            sampling_round_bits,
            outer_rbr_bits,
            distance_failure_bits,
        })
    }

    /// Build `PcsParams` matching this derived proximity budget.
    pub fn to_pcs_params(self, cap_log: usize) -> Result<PcsParams, CastorError> {
        PcsParams::new(
            self.log_rows + self.log_cols,
            self.log_rows,
            self.inv_rate.ilog2() as usize,
            self.queries,
            self.outer_tags,
            self.outer_fold_tags,
            cap_log,
        )
    }
}

fn find_max_feasible_radius<F>(
    hi_start: usize,
    target: f64,
    eval_radius: &F,
) -> Result<usize, CastorError>
where
    F: Fn(usize) -> Result<(usize, f64, f64, f64, f64), CastorError>,
{
    let mut lo = 0usize;
    let mut hi = hi_start;
    let mut best = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if let Ok((_, ood, init, fb, _)) = eval_radius(mid)
            && ood.min(init).min(fb) >= target
        {
            best = Some(mid);
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best.ok_or(CastorError::InvalidParameters(
        "no strict-Johnson radius meets the requested RBR budget",
    ))
}

/// Largest integer strict-Johnson radius `0 <= e < d` satisfying `(n - e)^2 > n * (n - d)` (§5.1).
///
/// Closed form: `e = n - 1 - floor(sqrt(n * (n - d)))`.
pub fn johnson_max_radius(length: usize, distance: usize) -> usize {
    assert!(length >= 2 && distance >= 1 && distance <= length);
    let n = length as u128;
    let d = distance as u128;
    let floor_sqrt = (n * (n - d)).isqrt();
    let e = n.saturating_sub(floor_sqrt + 1).min(d - 1) as usize;
    debug_assert!(((length - e) as u128).pow(2) > n * (n - d));
    e
}

/// Exact strict-Johnson list bound `L(n, d, e) = min(2n, floor(n(d-e) / ((n-e)^2 - n(n-d))))`
/// from eq. `(5.1)`.
pub fn johnson_list_bound(
    length: usize,
    distance: usize,
    radius: usize,
) -> Result<usize, CastorError> {
    use CastorError::InvalidParameters;
    if length < 2 || distance == 0 || distance > length || radius >= distance {
        return Err(InvalidParameters(
            "invalid code length, distance, or radius for Johnson bound",
        ));
    }
    if radius == 0 {
        return Ok(1);
    }
    let n = length as u128;
    let d = distance as u128;
    let e = radius as u128;
    let lhs = (n - e) * (n - e);
    let rhs = n * (n - d);
    if lhs <= rhs {
        return Err(InvalidParameters(
            "radius violates strict integer Johnson inequality (n-e)^2 > n(n-d)",
        ));
    }
    let cap = 2 * n;
    let bound = cap.min((n * (d - e)) / (lhs - rhs));
    Ok(bound.max(1).min(usize::MAX as u128) as usize)
}

/// OOD uniqueness collision bound `-log2(binom(L, 2) * (var_bits / 2^128)^tags)` (Theorem 5.1 eq. 5.2).
pub fn ood_collision_bits(list_bound: usize, var_bits: usize, tags: usize) -> f64 {
    if list_bound <= 1 || var_bits == 0 {
        return f64::INFINITY;
    }
    if tags == 0 {
        return 0.0;
    }
    let lf = list_bound as f64;
    let log2_err = (0.5 * lf * (lf - 1.0)).log2()
        + tags as f64 * ((var_bits as f64).log2() - 128.0);
    (-log2_err).max(0.0)
}

/// Virtual row folding correlated agreement round-1 error `-log2(eps_fold)` (Theorem 5.1 eq. 5.3).
pub fn fold_eps_bits(
    list_bound: usize,
    radius: usize,
    half_vars: usize,
    fold_tags: usize,
    theta: f64,
) -> f64 {
    if half_vars == 0 {
        return f64::INFINITY;
    }
    if fold_tags == 0 {
        return 0.0;
    }
    let inv_f = (-128.0_f64).exp2();
    let beta_col = (radius as f64 + 1.0) * inv_f;
    if !(theta > beta_col.max(inv_f) && theta <= 1.0) {
        return 0.0;
    }
    let l = list_bound.max(1) as f64;
    let log2_num = 3.0 * l.log2() + fold_tags as f64 * ((half_vars as f64).log2() - 128.0);
    let log2_den = theta.log2() + (theta - inv_f).log2() + (theta - beta_col).log2();
    let log2_err = (log2_num - log2_den).min(0.0);
    (-log2_err).max(0.0)
}

/// Optimal RBR security bits across all three rounds of one virtual row folding step:
/// - Round 1: `eps_fold(L, e, half_vars, fold_tags, theta)` (eq. 5.3)
/// - Round 2: `theta + 2L / |F|`
/// - Round 3: `L / |F|`
///
/// Returns `(min_round_bits, optimal_theta)`.
pub fn fold_round_bits(
    list_bound: usize,
    radius: usize,
    half_vars: usize,
    fold_tags: usize,
) -> (f64, f64) {
    let inv_f = (-128.0_f64).exp2();
    let l = list_bound.max(1) as f64;
    let round3 = (128.0 - l.log2()).max(0.0);
    let extra2 = 2.0 * l * inv_f;
    let floor_theta = ((radius as f64 + 1.0) * inv_f).max(inv_f);

    if half_vars == 0 {
        let theta = floor_theta * 1.000_001;
        let round2 = -(theta + extra2).log2();
        return (round2.min(round3).max(0.0), theta);
    }

    let mut lo = floor_theta.log2() + 1e-6;
    let mut hi = 0.0_f64;
    if lo >= hi {
        return (0.0, 1.0);
    }
    let mut best_bits = 0.0_f64;
    let mut best_theta = (0.5 * (lo + hi)).exp2();
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let theta = mid.exp2();
        let b1 = fold_eps_bits(list_bound, radius, half_vars, fold_tags, theta);
        let b2 = -(theta + extra2).log2();
        let cur = b1.min(b2).min(round3).max(0.0);
        if cur > best_bits {
            best_bits = cur;
            best_theta = theta;
        }
        if b1 > b2 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    (best_bits, best_theta)
}

/// Exact without-replacement hypergeometric error `-log2(binom(n - w, s) / binom(n, s))`.
pub fn without_replacement_error_bits(length: usize, mismatches: usize, queries: usize) -> f64 {
    if queries == 0 || mismatches == 0 {
        return 0.0;
    }
    if mismatches >= length || queries > length - mismatches {
        return f64::INFINITY;
    }
    let mut log2_prob = 0.0_f64;
    for i in 0..queries {
        let num = (length - mismatches - i) as f64;
        let den = (length - i) as f64;
        log2_prob += (num / den).log2();
    }
    (-log2_prob).max(0.0)
}

/// Smallest integer query count `q in 1..=length` whose without-replacement error
/// with `mismatches = radius + 1` is at most `2^-target_bits`.
pub fn min_without_replacement_queries(length: usize, radius: usize, target_bits: f64) -> usize {
    let w = radius.saturating_add(1).min(length);
    if w >= length {
        return 1;
    }
    let mut log2_prob = 0.0_f64;
    for s in 1..=length {
        if s > length - w {
            return s;
        }
        let num = (length - w - (s - 1)) as f64;
        let den = (length - (s - 1)) as f64;
        log2_prob += (num / den).log2();
        if -log2_prob >= target_bits {
            return s;
        }
    }
    length
}

/// Exact independent (with-replacement) sampling error `-q * log2((n - w) / n)` (eq. 5.9).
pub fn with_replacement_error_bits(length: usize, mismatches: usize, queries: usize) -> f64 {
    if queries == 0 || mismatches == 0 {
        return 0.0;
    }
    if mismatches >= length {
        return f64::INFINITY;
    }
    let per_query = if mismatches < length / 2 {
        -(-(mismatches as f64 / length as f64)).ln_1p() / std::f64::consts::LN_2
    } else {
        -((length - mismatches) as f64 / length as f64).log2()
    };
    (queries as f64 * per_query).max(0.0)
}

/// Smallest integer query count `q >= 1` satisfying `((n - e - 1) / n)^q <= 2^-target_bits`.
pub fn min_with_replacement_queries(length: usize, radius: usize, target_bits: f64) -> usize {
    let w = radius.saturating_add(1).min(length);
    if w >= length {
        return 1;
    }
    let per_query = with_replacement_error_bits(length, w, 1);
    let q = (target_bits / per_query).ceil() as usize;
    q.max(1)
}

/// Largest integer distance `d in 1..length` certified by a relative distance `delta`
/// with `ceil(delta * length) == d` and setup failure bits strictly above `rbr_bits`.
pub fn qa_max_certified_distance(
    k: usize,
    inv_rate: usize,
    rbr_bits: f64,
) -> Result<usize, CastorError> {
    Ok(qa_max_certified_distance_witness(k, inv_rate, rbr_bits)?.1)
}

fn open_lower_edge(a: usize, b: usize) -> f64 {
    if a == 0 {
        return 0.0_f64.next_up();
    }
    let mut shift = 52 + b.ilog2() - a.ilog2();
    if ((a as u128) << shift) < ((b as u128) << 52) {
        shift += 1;
    }
    let significand = (((a as u128) << shift) / b as u128) + 1;
    significand as f64 * 2.0_f64.powi(-(shift as i32))
}

fn qa_max_certified_distance_witness(
    k: usize,
    inv_rate: usize,
    rbr_bits: f64,
) -> Result<(f64, usize, f64), CastorError> {
    use CastorError::InvalidParameters;
    if k == 0 || inv_rate < 2 || !(0.0 < rbr_bits && rbr_bits < 128.0) {
        return Err(InvalidParameters(
            "invalid parameters for automatic QA distance derivation",
        ));
    }
    let length = k
        .checked_mul(inv_rate)
        .ok_or(InvalidParameters("code length overflows usize"))?;
    let mut lo = 1usize;
    let mut hi = length - 1;
    let mut best = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let delta = open_lower_edge(mid - 1, length);
        let bits = if delta < 1.0 {
            qa_distance_failure_bits(k, inv_rate, 128, delta)?
        } else {
            0.0
        };
        if bits > rbr_bits {
            best = Some((delta, mid, bits));
            lo = mid + 1;
        } else if mid == 1 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best.ok_or(InvalidParameters(
        "no positive QA distance meets the requested setup RBR budget",
    ))
}

/// Negative base-two log of the finite-code QA distance failure bound (Theorem 4.1 eq. 4.3).
pub fn qa_distance_failure_bits(
    k: usize,
    rate: usize,
    field_bits: usize,
    delta: f64,
) -> Result<f64, CastorError> {
    if k == 0
        || rate < 2
        || field_bits == 0
        || !(0.0 < delta && delta < 1.0 - (-(field_bits as f64)).exp2())
    {
        return Err(CastorError::InvalidParameters(
            "invalid distance bound parameters",
        ));
    }
    let q_bits = field_bits as f64;
    let entropy_bits = -delta * delta.log2() - (1.0 - delta) * (1.0 - delta).log2();
    let ln_q_minus_one = q_bits * std::f64::consts::LN_2 + (-(-q_bits).exp2()).ln_1p();
    let beta_ln_q = (rate - 1) as f64 * q_bits * std::f64::consts::LN_2
        - rate as f64 * (delta * ln_q_minus_one + entropy_bits * std::f64::consts::LN_2);
    if beta_ln_q <= 0.0 {
        return Ok(0.0);
    }
    let log_numerator = if beta_ln_q > 700.0 {
        (k as f64).ln() - beta_ln_q
    } else {
        let x = k as f64 * (-beta_ln_q).exp().ln_1p();
        if x > 700.0 {
            return Ok(0.0);
        }
        x.exp_m1().ln()
    };
    Ok(((ln_q_minus_one - log_numerator) / std::f64::consts::LN_2).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_johnson_radius_and_list_bound() {
        // n = 16, d = 12: n(n-d) = 64, (16-7)^2 = 81 > 64, (16-8)^2 = 64 (not strict)
        assert_eq!(johnson_max_radius(16, 12), 7);
        assert!(johnson_list_bound(16, 12, 8).is_err());
        assert_eq!(johnson_list_bound(16, 12, 7).unwrap(), (16 * 5) / (81 - 64));

        // d = n (K = 1): e = n - 1, L = min(2n, n / 1) = n
        assert_eq!(johnson_max_radius(8, 8), 7);
        assert_eq!(johnson_list_bound(8, 8, 7).unwrap(), 8);

        // e = 0 -> L = 1
        assert_eq!(johnson_list_bound(16, 4, 0).unwrap(), 1);
    }

    #[test]
    fn outer_100bit_rbr_passes_across_full_benchmark_range_n20_to_n30() {
        for ell in 16usize..=30 {
            let log_rows = 5;
            let log_cols = ell - log_rows;
            for inv_rate in [2usize, 4] {
                let b = ProximityBudget::derive(
                    log_rows,
                    log_cols,
                    inv_rate,
                    JohnsonRadiusMode::Endpoint,
                    100,
                    None,
                )
                .unwrap_or_else(|e| panic!("failed ell={ell} c={inv_rate}: {e}"));
                assert!(b.distance_failure_bits() > 100.0);
                assert!(b.ood_bits() >= 100.0, "ood ell={ell} c={inv_rate}: {}", b.ood_bits());
                assert!(
                    b.outer_rbr_bits() >= 100.0,
                    "rbr ell={ell} c={inv_rate}: {}",
                    b.outer_rbr_bits()
                );
                assert_eq!(b.outer_tags(), 2);
                assert_eq!(b.outer_fold_tags(), 4);
            }
        }
    }
}
