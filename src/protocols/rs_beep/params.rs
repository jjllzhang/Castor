//! Per-stage schedule presets, geometry validation, and pure RBR security budgets (Theorem 5.3).

use crate::{
    CastorError, ChallengeField as F,
    castor::params::{
        fold_round_bits, johnson_list_bound, johnson_max_radius, min_with_replacement_queries,
        ood_collision_bits, with_replacement_error_bits,
    },
    hash::{Digest, HashSpec, StreamingHasher},
};

/// Built-in inner rate-reducing schedule presets (§5.3 & plan §5).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InnerSchedulePreset {
    /// Tier E (`balanced`): `kappa = [3, 4, 4, ...]`, `r = [3, 4, 6, 8, 10, ...]`, `K_S <= 64`.
    Balanced,
    /// Tier C (`fast`): `kappa = [3, 4, 4, ...]`, `r = [2, 4, 6, 8, 10, ...]`, `K_S <= 64`.
    Fast,
    /// Theorem 5.3 asymptotic reference: `kappa = ceil(log2 ell)`, `r_1 = 2`, `Delta r = ceil(kappa/2)`.
    Thm53,
    /// Constant rate `1/8` (`kappa = 3, r = 3, K_S <= 128`) for ablation against rate reduction.
    FixedRate8,
}

impl InnerSchedulePreset {
    pub fn name(self) -> &'static str {
        match self {
            Self::Balanced => "balanced",
            Self::Fast => "fast",
            Self::Thm53 => "thm53",
            Self::FixedRate8 => "fixed-rate8",
        }
    }
}

/// Configuration for a single stage `i` of Protocol 2.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RsBeepStageConfig {
    /// Log interleaving factor `kappa_i >= 1` (`h_i = 2^{kappa_i}`).
    pub log_interleave: usize,
    /// Log inverse code rate `r_i >= 1` (`n_i = K_i * 2^{r_i}`, rate `2^{-r_i}`).
    pub log_blowup: usize,
    /// Number of independent with-replacement column queries `q_i >= 1`.
    pub queries: usize,
    /// Optional explicit strict-Johnson radius `e_i` (when `None`, uses exact `johnson_max_radius`).
    pub radius: Option<usize>,
}

/// Complete multi-stage rate-reducing schedule for Protocol 2.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RsBeepSchedule {
    pub stages: Vec<RsBeepStageConfig>,
    /// Number of full-table OOD pre-lock points `t'` per stage (default `2`).
    pub prelock_points: usize,
    /// Number of half-table OOD points `t_fold` per binary fold step (default `4`).
    pub fold_tags: usize,
    /// Optional Merkle cap log-width (default `0`).
    pub cap_log: usize,
}

/// Resolved per-stage geometry and strict-Johnson parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RsBeepStageSpec {
    pub(crate) log_total_msg: usize,
    pub(crate) step_interleave: usize,
    pub(crate) fold_bits: usize,
    pub(crate) log_row_msg: usize,
    pub(crate) log_blowup: usize,
    pub(crate) log_codeword_len: usize,
    pub(crate) radius: usize,
    pub(crate) list_bound: usize,
    pub(crate) queries: usize,
}

/// Per-stage pure RBR security breakdown for Protocol 2 (Theorem 5.3 eqs. 5.8–5.9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RsBeepStageBudget {
    pub stage_index: usize,
    pub log_interleave: usize,
    pub log_blowup: usize,
    pub log_row_msg_len: usize,
    pub log_codeword_len: usize,
    pub fold_bits: usize,
    pub radius: usize,
    pub list_bound: usize,
    pub queries: usize,
    pub prelock_round_bits: f64,
    pub fold_round_bits: f64,
    /// Exact independent with-replacement sampling error: `-q_i * log2((n_i - e_i - 1) / n_i)`.
    pub sampling_round_bits: f64,
    pub batch_round_bits: f64,
    pub stage_rbr_bits: f64,
}

/// Aggregate pure RBR security budget across all stages of Protocol 2.
#[derive(Clone, Debug, PartialEq)]
pub struct RsBeepBudget {
    pub stages: Vec<RsBeepStageBudget>,
    pub final_msg_len: usize,
    pub rbr_bits: f64,
}

impl RsBeepSchedule {
    /// Derive a concrete pure-RBR multi-stage schedule for `(ell, log_cols, log_inv_rate)`
    /// from one of the built-in presets (`Balanced`, `Fast`, `Thm53`, `FixedRate8`).
    pub fn from_preset(
        preset: InnerSchedulePreset,
        ell: usize,
        log_cols: usize,
        log_inv_rate: usize,
        rbr_bits: usize,
        cap_log: usize,
    ) -> Result<Self, CastorError> {
        use CastorError::InvalidParameters;
        if log_cols < 2 || !matches!(log_inv_rate, 1 | 2) || !(1..128).contains(&rbr_bits) {
            return Err(InvalidParameters(
                "invalid geometry or RBR target for inner schedule",
            ));
        }
        let target = rbr_bits as f64;
        let prelock_points = 2usize;
        let fold_tags = 4usize;

        let (kappas, blowups, max_final_log): (Vec<usize>, Vec<usize>, usize) = match preset {
            InnerSchedulePreset::Balanced => (
                vec![3, 4, 4, 4, 4, 4, 4, 4],
                vec![3, 4, 6, 8, 10, 12, 14, 16],
                6,
            ),
            InnerSchedulePreset::Fast => (
                vec![3, 4, 4, 4, 4, 4, 4, 4],
                vec![2, 4, 6, 8, 10, 12, 14, 16],
                6,
            ),
            InnerSchedulePreset::Thm53 => {
                let kappa = (ell.max(4) as f64).log2().ceil() as usize;
                let kappa = kappa.max(2);
                let dr = kappa.div_ceil(2);
                let mut ks = Vec::new();
                let mut rs = Vec::new();
                for i in 0..12 {
                    ks.push(kappa);
                    rs.push(2 + i * dr);
                }
                (ks, rs, kappa.saturating_sub(1))
            }
            InnerSchedulePreset::FixedRate8 => (vec![3; 12], vec![3; 12], 7),
        };

        let mut stages = Vec::new();
        let mut cur_vec_log = log_cols;
        let mut stage_idx = 0usize;

        loop {
            let desired_k = kappas[stage_idx.min(kappas.len() - 1)];
            let desired_r = blowups[stage_idx.min(blowups.len() - 1)];
            let step_interleave = if cur_vec_log <= 1 {
                cur_vec_log
            } else {
                desired_k.min(cur_vec_log - 1).max(1)
            };
            let log_row_msg = cur_vec_log - step_interleave;
            let fold_bits = step_interleave + if stage_idx == 0 { log_inv_rate } else { 0 };
            let log_total_msg = log_row_msg + fold_bits;

            // Clamp blowup so domain size fits comfortably in memory and field bits.
            let max_r = (F::BITS - log_row_msg)
                .min(28usize.saturating_sub(log_row_msg))
                .max(1);
            let log_blowup = desired_r.min(max_r).max(1);
            let log_n = log_row_msg + log_blowup;
            let n = 1usize << log_n;
            let k_row = 1usize << log_row_msg;
            let d_true = n - k_row + 1;

            let max_e = johnson_max_radius(n, d_true);
            let eval_e = |e: usize| -> Result<(usize, f64), CastorError> {
                let l = johnson_list_bound(n, d_true, e)?;
                let prelock = ood_collision_bits(l, log_total_msg, prelock_points);
                let (fb, _) = fold_round_bits(l, e, log_total_msg - 1, fold_tags);
                let batch = (128.0 - (l as f64).log2()).max(0.0);
                Ok((l, prelock.min(fb).min(batch)))
            };

            let radius = if eval_e(max_e)?.1 >= target {
                max_e
            } else {
                let mut lo = 0usize;
                let mut hi = max_e;
                let mut best = None;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    if let Ok((_, bits)) = eval_e(mid)
                        && bits >= target
                    {
                        best = Some(mid);
                        lo = mid + 1;
                    } else if mid == 0 {
                        break;
                    } else {
                        hi = mid - 1;
                    }
                }
                best.ok_or(InvalidParameters(
                    "no strict-Johnson radius meets inner stage RBR target",
                ))?
            };

            let queries = min_with_replacement_queries(n, radius, target);
            stages.push(RsBeepStageConfig {
                log_interleave: step_interleave,
                log_blowup,
                queries,
                radius: Some(radius),
            });

            cur_vec_log = log_row_msg;
            stage_idx += 1;
            if cur_vec_log <= max_final_log || cur_vec_log <= 1 {
                break;
            }
        }

        Ok(Self {
            stages,
            prelock_points,
            fold_tags,
            cap_log,
        })
    }

    pub(crate) fn stage_plan(
        &self,
        log_cols: usize,
        log_inv_rate: usize,
    ) -> Result<Vec<RsBeepStageSpec>, CastorError> {
        use CastorError::InvalidParameters;
        if log_cols < 2
            || !matches!(log_inv_rate, 1 | 2)
            || self.stages.is_empty()
            || self.fold_tags == 0
            || self.cap_log > 8
        {
            return Err(InvalidParameters(
                "invalid RS-BEEP geometry, stage list, or fold tag count",
            ));
        }

        let mut plan = Vec::with_capacity(self.stages.len());
        let mut cur_vec_log = log_cols;
        let max_fields = isize::MAX as usize / size_of::<F>();

        for (stage_idx, &st) in self.stages.iter().enumerate() {
            if st.log_interleave == 0
                || st.log_interleave > cur_vec_log
                || st.log_blowup == 0
                || st.queries == 0
            {
                return Err(InvalidParameters("invalid RS-BEEP stage configuration"));
            }
            let log_row_msg = cur_vec_log - st.log_interleave;
            let log_codeword_len = log_row_msg
                .checked_add(st.log_blowup)
                .ok_or(InvalidParameters("RS codeword length overflow"))?;
            if log_codeword_len >= usize::BITS as usize - 4 || log_codeword_len > F::BITS {
                return Err(InvalidParameters("RS codeword exceeds field dimension"));
            }
            let n = 1usize << log_codeword_len;
            if n > isize::MAX as usize / (2 * size_of::<Digest>()) {
                return Err(InvalidParameters("RS-BEEP Merkle tree is too large"));
            }
            if stage_idx == 0 {
                let packed_param =
                    n.saturating_mul(((1usize << log_inv_rate) - 1) << st.log_interleave);
                if packed_param > max_fields {
                    return Err(InvalidParameters("Stage 0 static RS table too large"));
                }
            }
            let fold_bits = st.log_interleave + if stage_idx == 0 { log_inv_rate } else { 0 };
            let log_total_msg = log_row_msg + fold_bits;
            let k_row = 1usize << log_row_msg;
            let d_true = n - k_row + 1;
            let radius = st.radius.unwrap_or_else(|| johnson_max_radius(n, d_true));
            let list_bound = johnson_list_bound(n, d_true, radius)?;
            if self.prelock_points == 0 && list_bound > 1 {
                return Err(InvalidParameters(
                    "RS-BEEP requires prelock_points >= 1 when list_bound > 1",
                ));
            }
            plan.push(RsBeepStageSpec {
                log_total_msg,
                step_interleave: st.log_interleave,
                fold_bits,
                log_row_msg,
                log_blowup: st.log_blowup,
                log_codeword_len,
                radius,
                list_bound,
                queries: st.queries,
            });
            cur_vec_log = log_row_msg;
        }
        Ok(plan)
    }

    /// Compute the exact pure RBR security budget across every stage of Protocol 2 (Theorem 5.3).
    pub fn budget(
        &self,
        log_cols: usize,
        log_inv_rate: usize,
    ) -> Result<RsBeepBudget, CastorError> {
        let plan = self.stage_plan(log_cols, log_inv_rate)?;
        let mut stages = Vec::with_capacity(plan.len());
        let mut rbr_bits = f64::INFINITY;

        for (idx, &spec) in plan.iter().enumerate() {
            let n = 1usize << spec.log_codeword_len;
            let e = spec.radius;
            let l = spec.list_bound;

            let prelock_round_bits = ood_collision_bits(l, spec.log_total_msg, self.prelock_points);

            let mut min_fold_bits = f64::INFINITY;
            for step in 0..spec.fold_bits {
                let half_vars = spec.log_total_msg - 1 - step;
                let (sb, _) = fold_round_bits(l, e, half_vars, self.fold_tags);
                min_fold_bits = min_fold_bits.min(sb);
            }

            let sampling_round_bits = with_replacement_error_bits(n, e + 1, spec.queries);

            let batch_round_bits = if let Some(next) = plan.get(idx + 1) {
                (128.0 - (next.list_bound as f64).log2()).max(0.0)
            } else {
                f64::INFINITY
            };

            let stage_rbr_bits = prelock_round_bits
                .min(min_fold_bits)
                .min(sampling_round_bits)
                .min(batch_round_bits);
            rbr_bits = rbr_bits.min(stage_rbr_bits);

            stages.push(RsBeepStageBudget {
                stage_index: idx,
                log_interleave: spec.step_interleave,
                log_blowup: spec.log_blowup,
                log_row_msg_len: spec.log_row_msg,
                log_codeword_len: spec.log_codeword_len,
                fold_bits: spec.fold_bits,
                radius: e,
                list_bound: l,
                queries: spec.queries,
                prelock_round_bits,
                fold_round_bits: min_fold_bits,
                sampling_round_bits,
                batch_round_bits,
                stage_rbr_bits,
            });
        }

        let final_msg_len = 1usize << plan.last().unwrap().log_row_msg;
        Ok(RsBeepBudget {
            stages,
            final_msg_len,
            rbr_bits,
        })
    }

    pub(crate) fn hash_into<H: HashSpec>(&self, hasher: &mut H::Hasher) {
        hasher.update(b"rs-beep-schedule/v4");
        hasher.update(&(self.stages.len() as u64).to_le_bytes());
        for st in &self.stages {
            hasher.update(&(st.log_interleave as u64).to_le_bytes());
            hasher.update(&(st.log_blowup as u64).to_le_bytes());
            hasher.update(&(st.queries as u64).to_le_bytes());
            hasher.update(&(st.radius.unwrap_or(usize::MAX) as u64).to_le_bytes());
        }
        hasher.update(&(self.prelock_points as u64).to_le_bytes());
        hasher.update(&(self.fold_tags as u64).to_le_bytes());
        hasher.update(&(self.cap_log as u64).to_le_bytes());
    }
}
