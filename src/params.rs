//! Matrix geometry and pure round-by-round (RBR) integer Johnson BEEP parameter planning.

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
    cap_log: usize,
}

impl PcsParams {
    pub fn new(
        ell: usize,
        log_rows: usize,
        log_inv_rate: usize,
        num_queries: usize,
        num_outer_tags: usize,
        cap_log: usize,
    ) -> Result<Self, CastorError> {
        use CastorError::InvalidParameters;

        if log_rows + 2 > ell || !matches!(log_inv_rate, 1 | 2) {
            return Err(InvalidParameters(
                "at least two column bits and inverse rate 2 or 4 are required",
            ));
        }
        if ell
            .checked_add(log_inv_rate)
            .is_none_or(|bits| bits >= usize::BITS as usize - 4)
        {
            return Err(InvalidParameters("encoded matrix does not fit in a vector"));
        }
        if num_queries == 0 || num_queries > 1 << (ell - log_rows + log_inv_rate) {
            return Err(InvalidParameters(
                "query count must be in 1..=encoded columns",
            ));
        }
        if cap_log > ell - log_rows + log_inv_rate {
            return Err(InvalidParameters("Merkle cap is wider than the tree"));
        }
        Ok(Self {
            ell,
            log_rows,
            log_inv_rate,
            num_queries,
            num_outer_tags,
            cap_log,
        })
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

/// Outer integer Johnson radius selection strategy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JohnsonRadiusMode {
    /// Certified closed-endpoint integer Johnson radius `n - ceil(sqrt(n * (n - d)))`.
    Endpoint,
    /// Interior point `floor((J(delta) - 0.001) * n)` (clamped to the certified endpoint).
    Interior,
    /// Explicit integer radius `e` verified against `(n - e)^2 >= n * (n - d)` and `e < d`.
    Explicit(usize),
}

/// Pure round-by-round (RBR) outer code proximity budget over `F_{2^128}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProximityBudget {
    pub distance: f64,
    pub abs_distance: usize,
    pub radius: usize,
    pub list_bound: usize,
    pub outer_tags: usize,
    pub queries: usize,
    pub theta: f64,
    pub tag_round_bits: f64,
    pub projection_round_bits: f64,
    pub sampling_round_bits: f64,
    pub outer_rbr_bits: f64,
    pub distance_failure_bits: f64,
}

impl ProximityBudget {
    /// Derive outer QA code parameters under the pure RBR soundness criterion
    /// (`eps_setup <= 2^-rbr_bits`, `max_j eps_j <= 2^-rbr_bits`).
    ///
    /// When `explicit_distance` is `None`, automatically selects the largest certified integer
    /// distance `d_out` satisfying `qa_distance_failure_bits > rbr_bits` for `(k, inv_rate)`.
    pub fn derive(
        log_rows: usize,
        log_cols: usize,
        inv_rate: usize,
        mode: JohnsonRadiusMode,
        rbr_bits: usize,
        explicit_distance: Option<f64>,
    ) -> Result<Self, CastorError> {
        use CastorError::InvalidParameters;

        if !(2..48).contains(&log_cols)
            || !matches!(inv_rate, 2 | 4)
            || !(1..128).contains(&rbr_bits)
        {
            return Err(InvalidParameters(
                "unsupported matrix size, inverse rate, or RBR target",
            ));
        }
        let k = 1usize << log_cols;
        let length = k
            .checked_mul(inv_rate)
            .ok_or(InvalidParameters("code length overflows usize"))?;
        let rows = 1usize
            .checked_shl(log_rows as u32)
            .ok_or(InvalidParameters("row count overflows usize"))?;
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
            let d0 = ((delta * length as f64).ceil() as usize).min(length - 1);
            (delta, d0, fail_bits)
        } else {
            let d0 = qa_max_certified_distance(k, inv_rate, target)?;
            let delta = d0 as f64 / length as f64;
            let fail_bits = qa_distance_failure_bits(k, inv_rate, 128, delta)?;
            (delta, d0, fail_bits)
        };

        let max_e = johnson_max_radius(length, abs_distance);
        let radius = match mode {
            JohnsonRadiusMode::Endpoint => max_e,
            JohnsonRadiusMode::Interior => {
                let j_delta = 1.0 - (1.0 - distance).sqrt();
                let target_gamma = (j_delta - 0.001).max(0.0);
                ((target_gamma * length as f64).floor() as usize).min(max_e)
            }
            JohnsonRadiusMode::Explicit(e) => e,
        };
        let list_bound = johnson_list_bound(length, abs_distance, radius)?;

        // Without-replacement column sampling error <= 2^-rbr_bits.
        let queries = min_without_replacement_queries(length, radius, target);
        let sampling_round_bits = without_replacement_error_bits(length, radius + 1, queries);

        // Row projection threshold: fix theta = 2^-(rbr_bits + 1) so theta + 2^-128 <= 2^-rbr_bits.
        let theta = (-(target + 1.0)).exp2();
        let inv_f = (-128.0_f64).exp2();
        let beta_col = (radius as f64 + 1.0) * inv_f;
        if theta <= beta_col.max(inv_f) {
            return Err(InvalidParameters(
                "column cancellation rate exceeds projection threshold theta",
            ));
        }
        let projection_round_bits = -(theta + inv_f).log2();
        if projection_round_bits < target {
            return Err(InvalidParameters(
                "row projection round misses the requested RBR budget",
            ));
        }

        // Commit-phase tag round: smallest u >= 1 with eps_lock + eps_seed(theta) <= 2^-rbr_bits.
        let (outer_tags, tag_round_bits) = if list_bound <= 1 {
            (0, f64::INFINITY)
        } else {
            let mut u = 1usize;
            loop {
                let bits =
                    beep_tag_round_bits(length, abs_distance, radius, rows, log_cols, u, theta)?;
                if bits >= target {
                    break (u, bits);
                }
                u += 1;
                if u > rows.saturating_mul(8).max(4096) {
                    return Err(InvalidParameters(
                        "outer tag count exceeds search bound for requested RBR target",
                    ));
                }
            }
        };

        let outer_rbr_bits = tag_round_bits
            .min(projection_round_bits)
            .min(sampling_round_bits);

        Ok(Self {
            distance,
            abs_distance,
            radius,
            list_bound,
            outer_tags,
            queries,
            theta,
            tag_round_bits,
            projection_round_bits,
            sampling_round_bits,
            outer_rbr_bits,
            distance_failure_bits,
        })
    }
}

/// Exact integer ceiling square root of a `u128`.
#[inline]
const fn isqrt_ceil_u128(n: u128) -> u128 {
    let s = n.isqrt();
    if s * s == n { s } else { s + 1 }
}

/// Largest integer Johnson radius `0 <= e < d` satisfying `(n - e)^2 >= n * (n - d)`.
pub fn johnson_max_radius(length: usize, distance: usize) -> usize {
    assert!(length >= 2 && distance >= 1 && distance < length);
    let n = length as u128;
    let d = distance as u128;
    let min_agree = isqrt_ceil_u128(n * (n - d));
    let e = n.saturating_sub(min_agree).min(d - 1) as usize;
    debug_assert!(((length - e) as u128).pow(2) >= n * (n - d));
    e
}

/// Interior and closed-endpoint integer second-moment Johnson list bound `L(n, d, e)`.
pub fn johnson_list_bound(
    length: usize,
    distance: usize,
    radius: usize,
) -> Result<usize, CastorError> {
    use CastorError::InvalidParameters;
    if length < 2 || distance == 0 || distance >= length || radius >= distance {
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
    if lhs < rhs {
        return Err(InvalidParameters(
            "radius exceeds certified integer Johnson endpoint",
        ));
    }
    let cap = 2 * (n - 1);
    let bound = if lhs == rhs {
        cap
    } else {
        cap.min((n * (d - e)) / (lhs - rhs))
    };
    Ok(bound.min(usize::MAX as u128) as usize)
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

/// Smallest integer query count `s in 1..=length` whose without-replacement error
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

/// Exact independent (with-replacement) sampling error `-q * log2((n - w) / n)`.
pub fn with_replacement_error_bits(length: usize, mismatches: usize, queries: usize) -> f64 {
    if queries == 0 || mismatches == 0 {
        return 0.0;
    }
    if mismatches >= length {
        return f64::INFINITY;
    }
    let per_query = -((length - mismatches) as f64 / length as f64).log2();
    (queries as f64 * per_query).max(0.0)
}

/// Smallest integer query count `q >= 1` satisfying `((n - e - 1) / n)^q <= 2^-target_bits`.
pub fn min_with_replacement_queries(length: usize, radius: usize, target_bits: f64) -> usize {
    let w = radius.saturating_add(1).min(length);
    if w >= length {
        return 1;
    }
    let per_query = -((length - w) as f64 / length as f64).log2();
    let q = (target_bits / per_query).ceil() as usize;
    q.max(1).min(length)
}

/// Tag-round combined error `-log2(eps_lock + eps_seed(theta))` over `F_{2^128}`.
pub fn beep_tag_round_bits(
    length: usize,
    distance: usize,
    radius: usize,
    rows: usize,
    var_bits: usize,
    tags: usize,
    theta: f64,
) -> Result<f64, CastorError> {
    let list_bound = johnson_list_bound(length, distance, radius)?;
    if list_bound <= 1 {
        return Ok(f64::INFINITY);
    }
    if tags == 0 || rows == 0 || var_bits == 0 {
        return Ok(0.0);
    }
    let inv_f = (-128.0_f64).exp2();
    let beta_col = (radius as f64 + 1.0) * inv_f;
    if !(theta > beta_col.max(inv_f) && theta <= 1.0) {
        return Ok(0.0);
    }
    let l = list_bound as f64;
    let log2_ratio = (var_bits as f64).log2() - 128.0;
    let log2_lock = (0.5 * l * (l - 1.0)).log2() + tags as f64 * log2_ratio;
    let log2_c = (rows as f64 + 1.0) * l.log2() + tags as f64 * log2_ratio;
    let mut log2_denom = (theta - beta_col).log2();
    for i in 0..rows {
        let sub = (128.0 * (i as f64 - rows as f64)).exp2();
        let diff = theta - sub;
        if diff <= 0.0 {
            return Ok(0.0);
        }
        log2_denom += diff.log2();
    }
    let log2_seed = (log2_c - log2_denom).min(0.0);
    let max_l = log2_lock.max(log2_seed);
    let min_l = log2_lock.min(log2_seed);
    let log2_sum = max_l + (min_l - max_l).exp2().ln_1p() / std::f64::consts::LN_2;
    Ok((-log2_sum).max(0.0))
}

/// Balanced RBR security bits `max_theta min(tag_round_bits(theta), -log2(theta + extra_round2))`
/// over `F_{2^128}` (used for binary BEEP folding rounds with `rows = 2`).
#[allow(dead_code)]
pub fn beep_balanced_rbr_bits(
    length: usize,
    distance: usize,
    radius: usize,
    rows: usize,
    var_bits: usize,
    tags: usize,
    extra_round2_err: f64,
) -> Result<f64, CastorError> {
    let list_bound = johnson_list_bound(length, distance, radius)?;
    if list_bound <= 1 {
        return Ok(if extra_round2_err > 0.0 {
            -extra_round2_err.log2()
        } else {
            f64::INFINITY
        });
    }
    let inv_f = (-128.0_f64).exp2();
    let floor_theta = ((radius as f64 + 1.0) * inv_f).max(inv_f);
    let mut lo = floor_theta.log2() + 1e-6;
    let mut hi = 0.0_f64;
    if lo >= hi {
        return Ok(0.0);
    }
    let mut best = 0.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let theta = mid.exp2();
        let b1 = beep_tag_round_bits(length, distance, radius, rows, var_bits, tags, theta)?;
        let b2 = -(theta + extra_round2_err).log2();
        best = best.max(b1.min(b2));
        if b1 > b2 {
            // Round 1 has slack; decrease theta (more negative log2) to raise Round 2 bits.
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(best)
}

/// Largest certified integer distance `d in 1..length` for `F_{2^128}` multipliers such that
/// `qa_distance_failure_bits(k, inv_rate, 128, d / length) >= rbr_bits + 1e-6`.
pub fn qa_max_certified_distance(
    k: usize,
    inv_rate: usize,
    rbr_bits: f64,
) -> Result<usize, CastorError> {
    use CastorError::InvalidParameters;
    if k == 0 || inv_rate < 2 || !(0.0 < rbr_bits && rbr_bits < 128.0) {
        return Err(InvalidParameters(
            "invalid parameters for automatic QA distance derivation",
        ));
    }
    let length = k
        .checked_mul(inv_rate)
        .ok_or(InvalidParameters("code length overflows usize"))?;
    let target = rbr_bits + 1e-6;
    let mut lo = 1usize;
    let mut hi = length - 1;
    let mut best = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let delta = mid as f64 / length as f64;
        if qa_distance_failure_bits(k, inv_rate, 128, delta)? >= target {
            best = Some(mid);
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

/// Negative base-two log of the finite-code QA distance failure bound, capped
/// below by zero. Assumes independent uniform spectra over the multiplier field.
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
    // Work in log space even when q^-beta underflows or k * q^-beta overflows exp_m1.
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
    fn rbr_100bit_reference_budgets_at_m24() {
        // N = 2^24, m = 32 (log_rows = 5), k = 2^19 (log_cols = 19), F_{2^128}, RBR 100-bit.
        let cases = [
            (2, 0.40, JohnsonRadiusMode::Interior, 235_303, 113, 273, 30, 100.10),
            (
                2,
                0.40,
                JohnsonRadiusMode::Endpoint,
                236_352,
                129_828,
                272,
                33,
                100.24,
            ),
            (4, 0.70, JohnsonRadiusMode::Interior, 946_397, 226, 116, 30, 100.44),
            (
                4,
                0.70,
                JohnsonRadiusMode::Endpoint,
                948_495,
                4_194_302,
                116,
                34,
                100.75,
            ),
        ];
        for (rate, delta, mode, exp_e, exp_l, exp_s, exp_u, exp_bits) in cases {
            let b = ProximityBudget::derive(5, 19, rate, mode, 100, Some(delta)).unwrap();
            assert_eq!(b.radius, exp_e, "radius mismatch rate={rate} mode={mode:?}");
            assert_eq!(b.list_bound, exp_l, "L mismatch rate={rate} mode={mode:?}");
            assert_eq!(b.queries, exp_s, "s mismatch rate={rate} mode={mode:?}");
            assert_eq!(b.outer_tags, exp_u, "u mismatch rate={rate} mode={mode:?}");
            assert!(
                (b.outer_rbr_bits - exp_bits).abs() < 0.01,
                "outer_rbr_bits={} expected={exp_bits}",
                b.outer_rbr_bits
            );
            assert!(b.distance_failure_bits > 130.98);
        }
    }

    #[test]
    fn auto_derived_distance_beats_fixed_presets_and_meets_rbr_budget() {
        for (rate, exp_s) in [(2, 243), (4, 111)] {
            let b = ProximityBudget::derive(5, 19, rate, JohnsonRadiusMode::Endpoint, 100, None)
                .unwrap();
            assert!(b.distance_failure_bits >= 100.0);
            assert!(b.outer_rbr_bits >= 100.0);
            assert_eq!(b.queries, exp_s);
        }
        // Also succeeds across wide range of log_cols.
        for log_cols in [4usize, 10, 15, 22] {
            for rate in [2usize, 4] {
                let b = ProximityBudget::derive(
                    5,
                    log_cols,
                    rate,
                    JohnsonRadiusMode::Endpoint,
                    100,
                    None,
                )
                .unwrap();
                assert!(b.distance_failure_bits >= 100.0);
                assert!(b.outer_rbr_bits >= 100.0);
            }
        }
    }

    #[test]
    fn closed_endpoint_johnson_and_inner_rs_stages() {
        // Exact equality (n - e)^2 == n*(n - d): n = 16, d = 12, e = 8 => 64 == 64 => L = 2*(n-1) = 30.
        assert_eq!(johnson_max_radius(16, 12), 8);
        assert_eq!(johnson_list_bound(16, 12, 8).unwrap(), 30);
        assert!(johnson_list_bound(16, 12, 9).is_err());

        // Inner rate-1/8 RS stages at k = 2^19.
        let stages = [
            (1usize << 19, 338_924, 104_985),
            (1usize << 16, 42_365, 10_924),
            (1usize << 13, 5_295, 1_259),
            (1usize << 10, 661, 140),
        ];
        for (n, exp_e, exp_l) in stages {
            let d_design = n - n / 8;
            let d_true = d_design + 1;
            let e = johnson_max_radius(n, d_design);
            assert_eq!(e, exp_e);
            assert_eq!(johnson_list_bound(n, d_true, e).unwrap(), exp_l);
            assert_eq!(min_with_replacement_queries(n, e, 100.0), 67);
            assert!(with_replacement_error_bits(n, e + 1, 67) >= 100.49);
            assert!(with_replacement_error_bits(n, e, 67) >= 100.24);
        }
    }

    #[test]
    fn rejects_invalid_explicit_distance_and_radius() {
        assert!(
            ProximityBudget::derive(5, 19, 2, JohnsonRadiusMode::Endpoint, 100, Some(0.45)).is_err()
        );
        assert!(
            ProximityBudget::derive(
                5,
                19,
                2,
                JohnsonRadiusMode::Explicit(236_353),
                100,
                Some(0.40)
            )
            .is_err()
        );
    }

    #[test]
    fn checks_matrix_and_query_shapes() {
        let p = PcsParams::new(5, 2, 2, 9, 4, 1).unwrap();
        assert_eq!(
            (
                p.rows(),
                p.cols(),
                p.inv_rate(),
                p.encoded_cols(),
                p.num_outer_tags()
            ),
            (4, 8, 4, 32, 4)
        );
        assert_eq!(p.num_values(), 32);
        assert!(PcsParams::new(5, 4, 1, 1, 1, 1).is_err());
        assert!(PcsParams::new(5, 2, 2, 33, 1, 1).is_err());
    }
}
