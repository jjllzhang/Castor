//! Multi-stage rate-reducing interleaved additive RS folding IOPP (Protocol 2, §5.3).
//!
//! Aligns with Protocol 2 & Theorem 5.3:
//! - Arbitrary per-stage schedule `(kappa_i, r_i, e_i, q_i)` with built-in presets:
//!   - `Balanced` (Tier E): `kappa = [3, 4, 4, ...]`, `r = [3, 4, 6, 8, 10, ...]`, `K_S <= 64`.
//!   - `Fast` (Tier C): `kappa = [3, 4, 4, ...]`, `r = [2, 4, 6, 8, 10, ...]`, `K_S <= 64`.
//!   - `Thm53`: asymptotic schedule `kappa = ceil(log2 ell)`, `r_1 = 2`, `Delta r = ceil(kappa / 2)`.
//!   - `FixedRate8`: constant `kappa = 3, r = 3, K_S <= 128` for direct ablation.
//! - Stage 0 (`i = 1` in paper): joint `(c * h_1) × K_1` interleaved additive RS table via
//!   dynamic Merkle tree (`TreeDomain::inner_dynamic(0, ...)`) + static multiplier Merkle tree
//!   (`TreeDomain::inner_static(...)`).
//! - Virtual row folding (`t_fold = 4` default) with half-table OOD tags + quadratic sumcheck.
//! - Independent uniform **with-replacement** queries `D_i^{q_i}` deduplicated for Merkle
//!   transmission/verification while preserving original tuple order & multiplicity in algebraic checks.
//! - Terminal stage verifier evaluates `E_S(v_S)_{x}` directly at only the `q_S` queried points
//!   in `O(q_S * K_S)` time (never allocating `O(n_S)`).

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{assume_init_vec, fill_uninit_slice, huge_uninit_vec, write_slice};
use crate::cantor_ntt::{encode, eval_at_index, eval_point_for_index, transpose_encode_sparse_add_into};
use crate::field::BinaryField;
use crate::hash::{Blake3Hash, Digest, HashSpec, StreamingHasher, TreeDomain};
use crate::merkle::{MerkleTree, MultiOpening, verify, write_fields};
use crate::params::{
    fold_round_bits, johnson_list_bound, johnson_max_radius, min_with_replacement_queries,
    ood_collision_bits, with_replacement_error_bits,
};
use crate::poly::{
    dot, eq_table, eval_halves_and_quad_step, eval_mle_points, fold_high_bit_inplace,
    scale_and_add_eq_tables, tensor_product,
};
use crate::transcript::dedup_queries;
use crate::{CastorError, ChallengeField as F, Transcript};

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
            return Err(InvalidParameters("invalid geometry or RBR target for inner schedule"));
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
            InnerSchedulePreset::FixedRate8 => (
                vec![3; 12],
                vec![3; 12],
                7,
            ),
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
            let max_r = (F::BITS - log_row_msg).min(28usize.saturating_sub(log_row_msg)).max(1);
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
                let packed_param = n.saturating_mul(((1usize << log_inv_rate) - 1) << st.log_interleave);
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
            + self.folds.iter().map(BeepFoldStep::size_bytes).sum::<usize>()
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

/// Column-interleaved additive RS codeword table backed by a domain-separated `MerkleTree<H>`.
pub(crate) struct InterleavedRsTable<H: HashSpec = Blake3Hash> {
    packed: Vec<F>,
    leaf_width: usize,
    log_leaves: usize,
    tree: MerkleTree<H>,
}

impl<H: HashSpec> InterleavedRsTable<H> {
    pub(crate) fn encode_vectors(
        vectors: &[&[F]],
        step_interleave: usize,
        log_blowup: usize,
        domain: TreeDomain,
    ) -> Self {
        assert!(!vectors.is_empty());
        let vec_len = vectors[0].len();
        assert!(vec_len.is_power_of_two());
        let rows_per_vec = 1usize << step_interleave;
        assert_eq!(vec_len % rows_per_vec, 0);
        let k_row = vec_len / rows_per_vec;
        let n = k_row << log_blowup;
        let leaf_width = vectors.len() * rows_per_vec;
        debug_assert_eq!(domain.width as usize, leaf_width);

        let mut row_slices = Vec::with_capacity(leaf_width);
        for &vec in vectors {
            assert_eq!(vec.len(), vec_len);
            for row in vec.chunks_exact(k_row) {
                row_slices.push(row);
            }
        }
        let codewords: Vec<Vec<F>> = if n <= 1_048_576 && n * leaf_width >= 32768 {
            row_slices
                .par_iter()
                .map(|&row| encode(row, log_blowup))
                .collect()
        } else {
            row_slices
                .iter()
                .map(|&row| encode(row, log_blowup))
                .collect()
        };

        let mut packed_uninit = huge_uninit_vec::<F>(n * leaf_width);
        let chunk_cols = n.min(256);
        let write_chunk = |(cid, dst_chunk): (usize, &mut [core::mem::MaybeUninit<F>])| {
            let col_base = cid * chunk_cols;
            for local_c in 0..chunk_cols {
                let col = col_base + local_c;
                let off = local_c * leaf_width;
                for (r, cw) in codewords.iter().enumerate() {
                    dst_chunk[off + r].write(cw[col]);
                }
            }
        };
        if n * leaf_width >= 32768 {
            packed_uninit
                .par_chunks_exact_mut(chunk_cols * leaf_width)
                .enumerate()
                .for_each(write_chunk);
        } else {
            packed_uninit
                .chunks_exact_mut(chunk_cols * leaf_width)
                .enumerate()
                .for_each(write_chunk);
        }
        drop(codewords);
        let packed = unsafe { assume_init_vec(packed_uninit) };
        let tree = MerkleTree::<H>::new(&packed, leaf_width, domain);
        Self {
            packed,
            leaf_width,
            log_leaves: n.ilog2() as usize,
            tree,
        }
    }

    pub(crate) fn root(&self) -> Digest {
        self.tree.root()
    }

    pub(crate) fn open(&self, unique_indices: &[usize], cap_log: usize) -> MultiOpening<F> {
        self.tree.open(
            &self.packed,
            self.leaf_width,
            unique_indices,
            cap_log.min(self.log_leaves),
        )
    }
}

#[derive(Clone, Debug)]
struct RankOneConstraint {
    coeff: F,
    factors: Vec<[F; 2]>,
}

impl RankOneConstraint {
    fn from_eq(coeff: F, point: &[F]) -> Self {
        Self {
            coeff,
            factors: point.iter().map(|&x| [F::ONE + x, x]).collect(),
        }
    }

    fn from_beta_point(coeff: F, r: &[F], log_inv_rate: usize, beta: F) -> Self {
        let mut factors = Vec::with_capacity(r.len() + log_inv_rate);
        for &x in r {
            factors.push([F::ONE + x, x]);
        }
        let mut pow = beta;
        for _ in 0..log_inv_rate {
            factors.push([F::ONE, pow]);
            pow = pow.square();
        }
        Self { coeff, factors }
    }

    #[inline]
    fn fold_high_and_scale(&mut self, alpha: F, eta0: F) {
        let [w0, w1] = self.factors.pop().expect("rank-1 constraint underflow");
        self.coeff *= eta0 * (w0 + alpha * (w0 + w1));
    }
}

/// Prover-side inner RS-BEEP backend holding the static Stage-1 multiplier RS Merkle tree.
pub(crate) struct RsBeepBackend<H: HashSpec = Blake3Hash> {
    pub(crate) verifier: RsBeepVerifier,
    parameters: InterleavedRsTable<H>,
}

/// Compact public verifier key for Protocol 2.
#[derive(Clone)]
pub(crate) struct RsBeepVerifier {
    pub(crate) schedule: RsBeepSchedule,
    pub(crate) log_cols: usize,
    pub(crate) log_inv_rate: usize,
    pub(crate) param_root: Digest,
}

impl<H: HashSpec> RsBeepBackend<H> {
    pub(crate) fn setup(
        schedule: RsBeepSchedule,
        log_cols: usize,
        log_inv_rate: usize,
        spectra: &[F],
    ) -> Result<Self, CastorError> {
        let plan = schedule.stage_plan(log_cols, log_inv_rate)?;
        let k = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        let num_params = inv_rate - 1;
        if spectra.len() != num_params * k {
            return Err(CastorError::InvalidParameters(
                "spectra length does not match RS-BEEP setup",
            ));
        }
        let param_vecs: Vec<&[F]> = spectra.chunks_exact(k).collect();
        let param_width = num_params << plan[0].step_interleave;
        let domain = TreeDomain::inner_static(F::NUM_BYTES, param_width);
        let parameters = InterleavedRsTable::<H>::encode_vectors(
            &param_vecs,
            plan[0].step_interleave,
            plan[0].log_blowup,
            domain,
        );
        let param_root = parameters.root();
        Ok(Self {
            verifier: RsBeepVerifier {
                schedule,
                log_cols,
                log_inv_rate,
                param_root,
            },
            parameters,
        })
    }

    pub(crate) fn commit(&self, spectrum: &[F]) -> InterleavedRsTable<H> {
        let st0 = self.verifier.schedule.stages[0];
        let dyn_width = 1usize << st0.log_interleave;
        let domain = TreeDomain::inner_dynamic(0, F::NUM_BYTES, dyn_width);
        InterleavedRsTable::<H>::encode_vectors(&[spectrum], st0.log_interleave, st0.log_blowup, domain)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prove(
        &self,
        dyn_table: &InterleavedRsTable<H>,
        spectrum: Vec<F>,
        spectra: &[F],
        r: &[F],
        beta: F,
        prelock_points: &[Vec<F>],
        sigmas_prime: &[F],
        mut mu: F,
        transcript: &mut Transcript<H>,
    ) -> RsBeepProof {
        let sched = &self.verifier.schedule;
        let plan = sched
            .stage_plan(self.verifier.log_cols, self.verifier.log_inv_rate)
            .expect("validated at setup");
        let k = 1usize << self.verifier.log_cols;
        let inv_rate = 1usize << self.verifier.log_inv_rate;

        let total_msg = inv_rate * k;
        let mut msg = if total_msg >= 65536 {
            let mut msg_uninit = huge_uninit_vec::<F>(total_msg);
            let chunk = k.min(16384);
            let chunks_per_blk = k / chunk;
            msg_uninit
                .par_chunks_exact_mut(chunk)
                .enumerate()
                .for_each(|(cid, dst)| {
                    let blk = cid / chunks_per_blk;
                    let off = (cid % chunks_per_blk) * chunk;
                    if blk == 0 {
                        write_slice(dst, &spectrum[off..off + chunk]);
                    } else {
                        let s_off = (blk - 1) * k + off;
                        write_slice(dst, &spectra[s_off..s_off + chunk]);
                    }
                });
            unsafe { assume_init_vec(msg_uninit) }
        } else {
            let mut v = Vec::with_capacity(total_msg);
            v.extend_from_slice(&spectrum);
            v.extend_from_slice(spectra);
            v
        };
        let mut u_vec = materialize_initial_u(
            self.verifier.log_cols,
            self.verifier.log_inv_rate,
            r,
            beta,
            prelock_points,
            sigmas_prime,
        );

        let mut stage0_folds = Vec::new();
        let mut stage0_dyn_opening = None;
        let mut stage0_param_opening = None;
        let mut stages_proof: Vec<RsBeepStageProof> = Vec::with_capacity(plan.len() - 1);

        let mut cur_table: Option<InterleavedRsTable<H>> = None;
        let mut cur_vars = self.verifier.log_cols + self.verifier.log_inv_rate;

        for (stage_idx, &spec) in plan.iter().enumerate() {
            debug_assert_eq!(cur_vars, spec.log_total_msg);
            let mut folds = Vec::with_capacity(spec.fold_bits);
            let mut alphas = Vec::with_capacity(spec.fold_bits);

            for _ in 0..spec.fold_bits {
                let half_vars = cur_vars - 1;
                let half = 1usize << half_vars;
                let z_pts = sample_points(transcript, b"beep-step-points", sched.fold_tags, half_vars);
                let z_refs: Vec<&[F]> = z_pts.iter().map(Vec::as_slice).collect();

                let (m0, m1) = msg.split_at(half);
                let (u0, u1) = u_vec.split_at(half);
                let (quad, half_tags) = eval_halves_and_quad_step(m0, m1, u0, u1, &z_refs);

                transcript.absorb_fields(b"beep-step-tags", half_tags.as_flattened());
                transcript.absorb_fields(b"beep-step-quad", &quad);
                let alpha = transcript.field(b"beep-fold-alpha");
                alphas.push(alpha);

                let g_alpha = quad[0] + alpha * (mu + quad[1] + alpha * quad[1]);
                let sigmas = transcript.fields(b"beep-step-sigma", 1 + sched.fold_tags);
                mu = sigmas[0] * g_alpha;
                for (j, &[t0, t1]) in half_tags.iter().enumerate() {
                    mu += sigmas[1 + j] * (t0 + alpha * (t0 + t1));
                }

                fold_high_bit_inplace(&mut msg, alpha);
                fold_high_bit_inplace(&mut u_vec, alpha);
                scale_and_add_eq_tables(&mut u_vec, sigmas[0], &z_refs, &sigmas[1..]);
                cur_vars = half_vars;
                folds.push(BeepFoldStep {
                    half_tags,
                    sumcheck: quad,
                });
            }

            if stage_idx == 0 {
                stage0_folds = folds;
            } else {
                stages_proof[stage_idx - 1].folds = folds;
            }

            alphas.reverse();
            let w_fold = eq_table(&alphas);

            if let Some(&next_spec) = plan.get(stage_idx + 1) {
                let next_width = 1usize << next_spec.step_interleave;
                let next_domain = TreeDomain::inner_dynamic(stage_idx + 1, F::NUM_BYTES, next_width);
                let next_table = InterleavedRsTable::<H>::encode_vectors(
                    &[&msg],
                    next_spec.step_interleave,
                    next_spec.log_blowup,
                    next_domain,
                );
                let next_root = next_table.root();
                transcript.absorb(b"beep-stage-root", &next_root);

                let next_xi = sample_points(
                    transcript,
                    b"beep-stage-prelock-pts",
                    sched.prelock_points,
                    cur_vars,
                );
                let next_xi_refs: Vec<&[F]> = next_xi.iter().map(Vec::as_slice).collect();
                let next_prelocks = eval_mle_points(&msg, &next_xi_refs);
                transcript.absorb_fields(b"beep-stage-prelocks", &next_prelocks);

                // Protocol 2 Step 2: independent uniform WITH-replacement queries, deduplicated for Merkle auth.
                let raw_q = transcript.columns_with_replacement(
                    b"beep-stage-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let (unique_q, pos_map) = dedup_queries(&raw_q);
                let y_unique = if stage_idx == 0 {
                    let dyn_open = dyn_table.open(&unique_q, sched.cap_log);
                    let param_open = self.parameters.open(&unique_q, sched.cap_log);
                    let vals = fold_stage0_columns(
                        &w_fold,
                        &dyn_open.values,
                        &param_open.values,
                        1usize << spec.step_interleave,
                        (inv_rate - 1) * (1usize << spec.step_interleave),
                    );
                    stage0_dyn_opening = Some(dyn_open);
                    stage0_param_opening = Some(param_open);
                    vals
                } else {
                    let prev_table = cur_table.as_ref().expect("stage table present");
                    let open = prev_table.open(&unique_q, sched.cap_log);
                    let vals = fold_stage_columns(&w_fold, &open.values, 1usize << spec.fold_bits);
                    stages_proof[stage_idx - 1].opening = open;
                    vals
                };

                // Separate RBR round for batching coefficients (preserving original tuple order & multiplicity).
                let batch_alphas = transcript.fields(
                    b"beep-stage-batch",
                    1 + sched.prelock_points + raw_q.len(),
                );
                let alpha_prev = batch_alphas[0];
                let alpha_locks = &batch_alphas[1..1 + sched.prelock_points];
                let alpha_cols = &batch_alphas[1 + sched.prelock_points..];

                let mut col_sum = F::ZERO;
                let mut combined_weights = F::zero_vec(unique_q.len());
                for (j, &u_idx) in pos_map.iter().enumerate() {
                    let w = alpha_cols[j];
                    col_sum += w * y_unique[u_idx];
                    combined_weights[u_idx] += w;
                }
                mu = alpha_prev * mu + dot(alpha_locks, &next_prelocks) + col_sum;

                scale_and_add_eq_tables(&mut u_vec, alpha_prev, &next_xi_refs, alpha_locks);
                let sparse_entries: Vec<(usize, F)> = unique_q
                    .iter()
                    .copied()
                    .zip(combined_weights)
                    .filter(|&(_, w)| w != F::ZERO)
                    .collect();
                transpose_encode_sparse_add_into(&sparse_entries, &mut u_vec, spec.log_blowup);

                stages_proof.push(RsBeepStageProof {
                    root: next_root,
                    prelocks: next_prelocks,
                    folds: Vec::new(),
                    opening: MultiOpening {
                        values: Vec::new(),
                        siblings: Vec::new(),
                        cap: Vec::new(),
                    },
                });
                cur_table = Some(next_table);
            } else {
                // Protocol 2 Step 3: send plaintext final vector `v_S`, draw with-replacement queries `Q_S`.
                transcript.absorb_fields(b"beep-final-message", &msg);
                let raw_q = transcript.columns_with_replacement(
                    b"beep-final-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let (unique_q, _) = dedup_queries(&raw_q);
                if stage_idx == 0 {
                    stage0_dyn_opening = Some(dyn_table.open(&unique_q, sched.cap_log));
                    stage0_param_opening = Some(self.parameters.open(&unique_q, sched.cap_log));
                } else {
                    let prev_table = cur_table.as_ref().expect("final stage table present");
                    stages_proof[stage_idx - 1].opening = prev_table.open(&unique_q, sched.cap_log);
                }
            }
        }

        RsBeepProof {
            stage0_folds,
            stage0_dyn_opening: stage0_dyn_opening.expect("stage 0 dyn opening populated"),
            stage0_param_opening: stage0_param_opening.expect("stage 0 param opening populated"),
            stages: stages_proof,
            final_message: msg,
        }
    }
}

impl RsBeepVerifier {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify<H: HashSpec>(
        &self,
        spectrum_root: &Digest,
        r: &[F],
        beta: F,
        prelock_points: &[Vec<F>],
        sigmas_prime: &[F],
        mut mu: F,
        proof: &RsBeepProof,
        transcript: &mut Transcript<H>,
    ) -> Result<(), CastorError> {
        use CastorError::InvalidProof;
        let sched = &self.schedule;
        let plan = sched
            .stage_plan(self.log_cols, self.log_inv_rate)
            .map_err(|_| InvalidProof("RS-BEEP invalid schedule"))?;
        let inv_rate = 1usize << self.log_inv_rate;

        if proof.stages.len() + 1 != plan.len()
            || proof.stage0_folds.len() != plan[0].fold_bits
            || proof.final_message.len() != 1usize << plan.last().unwrap().log_row_msg
        {
            return Err(InvalidProof("RS-BEEP proof shape"));
        }
        for (stage_proof, &spec) in proof.stages.iter().zip(&plan[1..]) {
            if stage_proof.prelocks.len() != sched.prelock_points
                || stage_proof.folds.len() != spec.fold_bits
            {
                return Err(InvalidProof("RS-BEEP stage proof shape"));
            }
        }

        let mut terms = Vec::with_capacity(1 + prelock_points.len());
        terms.push(RankOneConstraint::from_beta_point(
            sigmas_prime[0],
            r,
            self.log_inv_rate,
            beta,
        ));
        for (pt, &g) in prelock_points.iter().zip(&sigmas_prime[1..]) {
            terms.push(RankOneConstraint::from_eq(g, pt));
        }

        let mut cur_vars = self.log_cols + self.log_inv_rate;

        for (stage_idx, &spec) in plan.iter().enumerate() {
            let folds = if stage_idx == 0 {
                &proof.stage0_folds
            } else {
                &proof.stages[stage_idx - 1].folds
            };
            let mut alphas = Vec::with_capacity(spec.fold_bits);

            for step in folds {
                if step.half_tags.len() != sched.fold_tags {
                    return Err(InvalidProof("RS-BEEP step tag count"));
                }
                let half_vars = cur_vars - 1;
                let z_pts = sample_points(transcript, b"beep-step-points", sched.fold_tags, half_vars);
                transcript.absorb_fields(b"beep-step-tags", step.half_tags.as_flattened());
                transcript.absorb_fields(b"beep-step-quad", &step.sumcheck);
                let alpha = transcript.field(b"beep-fold-alpha");
                alphas.push(alpha);

                let [g0, c2] = step.sumcheck;
                let g_alpha = g0 + alpha * (mu + c2 + alpha * c2);
                let sigmas = transcript.fields(b"beep-step-sigma", 1 + sched.fold_tags);
                mu = sigmas[0] * g_alpha;
                for (j, &[t0, t1]) in step.half_tags.iter().enumerate() {
                    mu += sigmas[1 + j] * (t0 + alpha * (t0 + t1));
                }

                for term in &mut terms {
                    term.fold_high_and_scale(alpha, sigmas[0]);
                }
                for (j, pt) in z_pts.iter().enumerate() {
                    terms.push(RankOneConstraint::from_eq(sigmas[1 + j], pt));
                }
                cur_vars = half_vars;
            }

            alphas.reverse();
            let w_fold = eq_table(&alphas);
            let dyn_width = 1usize << spec.step_interleave;
            let param_width = (inv_rate - 1) * dyn_width;
            let cap = sched.cap_log.min(spec.log_codeword_len);

            if stage_idx + 1 < plan.len() {
                let next_stage = &proof.stages[stage_idx];
                transcript.absorb(b"beep-stage-root", &next_stage.root);
                let next_xi = sample_points(
                    transcript,
                    b"beep-stage-prelock-pts",
                    sched.prelock_points,
                    cur_vars,
                );
                transcript.absorb_fields(b"beep-stage-prelocks", &next_stage.prelocks);

                let raw_q = transcript.columns_with_replacement(
                    b"beep-stage-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let (unique_q, pos_map) = dedup_queries(&raw_q);
                let y_unique = if stage_idx == 0 {
                    let dom_dyn = TreeDomain::inner_dynamic(0, F::NUM_BYTES, dyn_width);
                    let dom_stat = TreeDomain::inner_static(F::NUM_BYTES, param_width);
                    if !verify::<F, H>(
                        spectrum_root,
                        &unique_q,
                        &proof.stage0_dyn_opening,
                        dyn_width,
                        spec.log_codeword_len,
                        cap,
                        dom_dyn,
                    ) || !verify::<F, H>(
                        &self.param_root,
                        &unique_q,
                        &proof.stage0_param_opening,
                        param_width,
                        spec.log_codeword_len,
                        cap,
                        dom_stat,
                    ) {
                        return Err(InvalidProof("RS-BEEP stage 0 authentication"));
                    }
                    fold_stage0_columns(
                        &w_fold,
                        &proof.stage0_dyn_opening.values,
                        &proof.stage0_param_opening.values,
                        dyn_width,
                        param_width,
                    )
                } else {
                    let prev_stage = &proof.stages[stage_idx - 1];
                    let width = 1usize << spec.fold_bits;
                    let dom = TreeDomain::inner_dynamic(stage_idx, F::NUM_BYTES, width);
                    if !verify::<F, H>(
                        &prev_stage.root,
                        &unique_q,
                        &prev_stage.opening,
                        width,
                        spec.log_codeword_len,
                        cap,
                        dom,
                    ) {
                        return Err(InvalidProof("RS-BEEP stage authentication"));
                    }
                    fold_stage_columns(&w_fold, &prev_stage.opening.values, width)
                };

                let batch_alphas = transcript.fields(
                    b"beep-stage-batch",
                    1 + sched.prelock_points + raw_q.len(),
                );
                let alpha_prev = batch_alphas[0];
                let alpha_locks = &batch_alphas[1..1 + sched.prelock_points];
                let alpha_cols = &batch_alphas[1 + sched.prelock_points..];

                let mut col_sum = F::ZERO;
                let mut combined_weights = F::zero_vec(unique_q.len());
                for (j, &u_idx) in pos_map.iter().enumerate() {
                    let w = alpha_cols[j];
                    col_sum += w * y_unique[u_idx];
                    combined_weights[u_idx] += w;
                }
                mu = alpha_prev * mu + dot(alpha_locks, &next_stage.prelocks) + col_sum;

                for term in &mut terms {
                    term.coeff *= alpha_prev;
                }
                for (pt, &w) in next_xi.iter().zip(alpha_locks) {
                    terms.push(RankOneConstraint::from_eq(w, pt));
                }
                for (&col_idx, &w) in unique_q.iter().zip(&combined_weights) {
                    if w != F::ZERO {
                        let pt = eval_point_for_index(col_idx, cur_vars);
                        terms.push(RankOneConstraint::from_eq(w, &pt));
                    }
                }
            } else {
                transcript.absorb_fields(b"beep-final-message", &proof.final_message);
                let final_len = 1usize << cur_vars;
                let mut u_final = F::zero_vec(final_len);
                for term in &terms {
                    debug_assert_eq!(term.factors.len(), cur_vars);
                    let t = tensor_product(&term.factors);
                    for (dst, &val) in u_final.iter_mut().zip(&t) {
                        *dst += term.coeff * val;
                    }
                }
                if dot(&u_final, &proof.final_message) != mu {
                    return Err(InvalidProof("RS-BEEP final linear inner product"));
                }

                let raw_q = transcript.columns_with_replacement(
                    b"beep-final-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let (unique_q, _) = dedup_queries(&raw_q);
                let y_unique = if stage_idx == 0 {
                    let dom_dyn = TreeDomain::inner_dynamic(0, F::NUM_BYTES, dyn_width);
                    let dom_stat = TreeDomain::inner_static(F::NUM_BYTES, param_width);
                    if !verify::<F, H>(
                        spectrum_root,
                        &unique_q,
                        &proof.stage0_dyn_opening,
                        dyn_width,
                        spec.log_codeword_len,
                        cap,
                        dom_dyn,
                    ) || !verify::<F, H>(
                        &self.param_root,
                        &unique_q,
                        &proof.stage0_param_opening,
                        param_width,
                        spec.log_codeword_len,
                        cap,
                        dom_stat,
                    ) {
                        return Err(InvalidProof("RS-BEEP final stage 0 authentication"));
                    }
                    fold_stage0_columns(
                        &w_fold,
                        &proof.stage0_dyn_opening.values,
                        &proof.stage0_param_opening.values,
                        dyn_width,
                        param_width,
                    )
                } else {
                    let last_stage = &proof.stages[stage_idx - 1];
                    let width = 1usize << spec.fold_bits;
                    let dom = TreeDomain::inner_dynamic(stage_idx, F::NUM_BYTES, width);
                    if !verify::<F, H>(
                        &last_stage.root,
                        &unique_q,
                        &last_stage.opening,
                        width,
                        spec.log_codeword_len,
                        cap,
                        dom,
                    ) {
                        return Err(InvalidProof("RS-BEEP final stage authentication"));
                    }
                    fold_stage_columns(&w_fold, &last_stage.opening.values, width)
                };

                // O(q_S * K_S) direct point evaluation — avoids O(n_S log n_S) full-domain re-encoding!
                for (&col_idx, &observed) in unique_q.iter().zip(&y_unique) {
                    if observed != eval_at_index(&proof.final_message, col_idx) {
                        return Err(InvalidProof("RS-BEEP final codeword consistency"));
                    }
                }
            }
        }
        Ok(())
    }
}

fn sample_points<H: HashSpec>(
    transcript: &mut Transcript<H>,
    label: &[u8],
    count: usize,
    dims: usize,
) -> Vec<Vec<F>> {
    if count == 0 {
        return Vec::new();
    }
    if dims == 0 {
        return vec![Vec::new(); count];
    }
    let flat = transcript.fields(label, count * dims);
    flat.chunks_exact(dims).map(<[F]>::to_vec).collect()
}

fn fold_stage0_columns(
    w_fold: &[F],
    dyn_values: &[F],
    param_values: &[F],
    dyn_width: usize,
    param_width: usize,
) -> Vec<F> {
    let w_dyn = &w_fold[..dyn_width];
    let w_param = &w_fold[dyn_width..];
    debug_assert_eq!(w_param.len(), param_width);
    dyn_values
        .chunks_exact(dyn_width)
        .zip(param_values.chunks_exact(param_width))
        .map(|(d, p)| dot(w_dyn, d) + dot(w_param, p))
        .collect()
}

fn fold_stage_columns(w_fold: &[F], values: &[F], width: usize) -> Vec<F> {
    debug_assert_eq!(w_fold.len(), width);
    values
        .chunks_exact(width)
        .map(|col| dot(w_fold, col))
        .collect()
}

fn materialize_initial_u(
    log_cols: usize,
    log_inv_rate: usize,
    r: &[F],
    beta: F,
    prelock_points: &[Vec<F>],
    sigmas_prime: &[F],
) -> Vec<F> {
    let k = 1usize << log_cols;
    let inv_rate = 1usize << log_inv_rate;
    let total = inv_rate * k;
    let eq_r = eq_table(r);
    let mut beta_pows = Vec::with_capacity(inv_rate);
    let mut bp = sigmas_prime[0];
    for _ in 0..inv_rate {
        beta_pows.push(bp);
        bp *= beta;
    }

    let mut u_vec = if total >= 32768 {
        let mut u_uninit = huge_uninit_vec::<F>(total);
        let chunk = k.min(16384);
        let chunks_per_blk = k / chunk;
        u_uninit
            .par_chunks_exact_mut(chunk)
            .enumerate()
            .for_each(|(cid, dst_u)| {
                let blk = cid / chunks_per_blk;
                let off = (cid % chunks_per_blk) * chunk;
                let dst = fill_uninit_slice(dst_u, F::ZERO);
                F::scale_slice(&eq_r[off..off + chunk], dst, beta_pows[blk]);
            });
        unsafe { assume_init_vec(u_uninit) }
    } else {
        let mut u = F::zero_vec(total);
        for (blk, &scale) in beta_pows.iter().enumerate() {
            F::scale_slice(&eq_r, &mut u[blk * k..(blk + 1) * k], scale);
        }
        u
    };

    if !prelock_points.is_empty() {
        let refs: Vec<&[F]> = prelock_points.iter().map(Vec::as_slice).collect();
        scale_and_add_eq_tables(&mut u_vec, F::ONE, &refs, &sigmas_prime[1..]);
    }
    u_vec
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::hash::{Blake3Hash, Sha256Hash};

    #[test]
    fn rate_reducing_presets_meet_100bit_rbr_across_n20_to_n30() {
        for preset in [
            InnerSchedulePreset::Balanced,
            InnerSchedulePreset::Fast,
            InnerSchedulePreset::Thm53,
            InnerSchedulePreset::FixedRate8,
        ] {
            for ell in [20usize, 24, 28, 30] {
                let log_cols = ell - 5;
                for log_inv_rate in [1usize, 2] {
                    let sched = RsBeepSchedule::from_preset(
                        preset,
                        ell,
                        log_cols,
                        log_inv_rate,
                        100,
                        0,
                    )
                    .unwrap_or_else(|e| panic!("preset={preset:?} ell={ell} nu={log_inv_rate}: {e}"));
                    let budget = sched.budget(log_cols, log_inv_rate).unwrap();
                    assert!(
                        budget.rbr_bits >= 100.0,
                        "preset={preset:?} ell={ell} nu={log_inv_rate} rbr={}",
                        budget.rbr_bits
                    );
                }
            }
        }
    }

    fn run_roundtrip<H: HashSpec>(
        log_cols: usize,
        log_inv_rate: usize,
        preset: InnerSchedulePreset,
    ) {
        let mut rng = StdRng::seed_from_u64(0x5253_4245 ^ ((log_cols as u64) << 8) ^ log_inv_rate as u64);
        let sched =
            RsBeepSchedule::from_preset(preset, log_cols + 5, log_cols, log_inv_rate, 100, 0)
                .unwrap();
        let k = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        let spectrum: Vec<F> = (0..k).map(|_| F::random(&mut rng)).collect();
        let spectra: Vec<F> = (0..(inv_rate - 1) * k).map(|_| F::random(&mut rng)).collect();

        let backend = RsBeepBackend::<H>::setup(sched.clone(), log_cols, log_inv_rate, &spectra).unwrap();
        let dyn_table = backend.commit(&spectrum);

        let r: Vec<F> = (0..log_cols).map(|_| F::random(&mut rng)).collect();
        let beta = F::random(&mut rng);
        let prelock_points: Vec<Vec<F>> = (0..sched.prelock_points)
            .map(|_| (0..log_cols + log_inv_rate).map(|_| F::random(&mut rng)).collect())
            .collect();
        let sigmas: Vec<F> = (0..1 + sched.prelock_points)
            .map(|_| F::random(&mut rng))
            .collect();

        let eq_r = eq_table(&r);
        let mut y_beta = dot(&eq_r, &spectrum);
        let mut beta_pow = beta;
        for chunk in spectra.chunks_exact(k) {
            y_beta += beta_pow * dot(&eq_r, chunk);
            beta_pow *= beta;
        }
        let mut joint = Vec::with_capacity(inv_rate * k);
        joint.extend_from_slice(&spectrum);
        joint.extend_from_slice(&spectra);
        let prelock_refs: Vec<&[F]> = prelock_points.iter().map(Vec::as_slice).collect();
        let prelocks = eval_mle_points(&joint, &prelock_refs);
        let mu_lin = sigmas[0] * y_beta + dot(&sigmas[1..], &prelocks);

        let mut pt = Transcript::<H>::new(b"rs-beep/v4");
        let proof = backend.prove(
            &dyn_table,
            spectrum,
            &spectra,
            &r,
            beta,
            &prelock_points,
            &sigmas,
            mu_lin,
            &mut pt,
        );
        let mut wire = Vec::new();
        proof.write_bytes(&mut wire);
        assert_eq!(wire.len(), proof.size_bytes());

        let mut vt = Transcript::<H>::new(b"rs-beep/v4");
        backend
            .verifier
            .verify(
                &dyn_table.root(),
                &r,
                beta,
                &prelock_points,
                &sigmas,
                mu_lin,
                &proof,
                &mut vt,
            )
            .unwrap();

        let mut vt_bad = Transcript::<H>::new(b"rs-beep/v4");
        assert!(
            backend
                .verifier
                .verify(
                    &dyn_table.root(),
                    &r,
                    beta,
                    &prelock_points,
                    &sigmas,
                    mu_lin + F::ONE,
                    &proof,
                    &mut vt_bad,
                )
                .is_err()
        );
    }

    #[test]
    fn rate_reducing_roundtrips_blake3_and_sha256() {
        run_roundtrip::<Blake3Hash>(11, 1, InnerSchedulePreset::Balanced);
        run_roundtrip::<Blake3Hash>(11, 2, InnerSchedulePreset::Fast);
        run_roundtrip::<Sha256Hash>(10, 1, InnerSchedulePreset::Thm53);
        run_roundtrip::<Sha256Hash>(9, 2, InnerSchedulePreset::Balanced);
    }
}
