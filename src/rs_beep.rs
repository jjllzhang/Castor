//! Multi-stage interleaved additive RS + BEEP constrained linear inner product IOPP.
//!
//! - Joint `8c`-row interleaved rate-1/8 additive RS code at Stage 0 via dual physical Merkle trees
//!   (dynamic `cm_in` hashing `8` spectrum symbols per leaf + static `cm_A` hashing `8(c-1)`
//!   multiplier symbols per leaf).
//! - Binary BEEP folding with half-table evaluation tags and quadratic sumcheck, rolling into a
//!   single constrained linear inner product via fresh independent uniform batching coefficients.
//! - Two-round stage transitions: commit new stage root -> pre-lock -> sample & authenticate old
//!   stage columns -> independently sample fresh linear batching coefficients and update prover
//!   weights in one transpose Cantor NTT.
//! - Direct plaintext terminal message verification and local RS re-encoding check on the final stage.

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{assume_init_vec, fill_uninit_slice, huge_uninit_vec, write_slice};
use crate::cantor_ntt::{encode, eval_point_for_index, transpose_encode_sparse_add_into};
use crate::field::BinaryField;
use crate::merkle::{MerkleTree, verify, write_fields};
use crate::params::{
    beep_balanced_rbr_bits, johnson_list_bound, johnson_max_radius,
    min_without_replacement_queries, with_replacement_error_bits, without_replacement_error_bits,
};
use crate::poly::{
    dot, eq_table, eval_halves_and_quad_step, eval_mle_points, fold_high_bit_inplace,
    scale_and_add_eq_tables, tensor_product,
};
use crate::{CastorError, ChallengeField as F, Digest, MultiOpening, Transcript};

/// Configuration for the multi-stage interleaved additive RS + BEEP inner IOPP.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RsBeepConfig {
    /// Log inverse code rate per stage (default `3`, i.e., rate `1/8`, design distance `7/8`).
    pub log_blowup: usize,
    /// Log interleaved rows per vector per stage (default `3`, i.e., `8` rows).
    pub log_interleave: usize,
    /// Maximum log length of the plaintext terminal message (`>= 1`, default `7`, i.e., `2..=128` elements).
    pub max_final_log_size: usize,
    /// Number of pre-lock points per stage `u_in` (default `2`; zero requires `L = 1` at every stage).
    pub prelock_points: usize,
    /// Number of half-table evaluation tag points per binary fold step `u_step` (default `5`).
    pub step_tags: usize,
    /// Column queries per stage (default `67` for rate `1/8`, pure 100-bit RBR).
    pub queries: usize,
    /// Optional Merkle tree cap log-width (default `0`, no cap).
    pub cap_log: usize,
}

impl Default for RsBeepConfig {
    fn default() -> Self {
        Self {
            log_blowup: 3,
            log_interleave: 3,
            max_final_log_size: 7,
            prelock_points: 2,
            step_tags: 5,
            queries: 67,
            cap_log: 0,
        }
    }
}

/// Geometry of a single stage in the RS-BEEP inner IOPP.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RsBeepStageSpec {
    /// Log total message elements entering this stage (`log_cols + log_inv_rate` at Stage 0).
    pub(crate) log_total_msg: usize,
    /// Interleaving bits per vector in this stage (`<= log_interleave`).
    pub(crate) step_interleave: usize,
    /// Number of binary row-folding steps in this stage (`step_interleave + log_inv_rate` at Stage 0).
    pub(crate) fold_bits: usize,
    /// Log length of each RS row message (`log_total_msg - fold_bits >= 1`).
    pub(crate) log_row_msg: usize,
    /// Log codeword length `log_row_msg + log_blowup`.
    pub(crate) log_codeword_len: usize,
    /// Integer Johnson radius at the design distance `n-k`.
    pub(crate) radius: usize,
    /// Johnson list bound at `radius`, using the true RS distance `n-k+1`.
    pub(crate) list_bound: usize,
    /// Clamped number of distinct column queries on this stage (`<= 1 << log_codeword_len`).
    pub(crate) queries: usize,
}

/// Per-stage pure round-by-round (RBR) security breakdown for the RS-BEEP inner IOPP.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RsBeepStageBudget {
    pub log_codeword_len: usize,
    pub log_row_msg_len: usize,
    pub fold_bits: usize,
    pub radius: usize,
    pub list_bound: usize,
    pub queries: usize,
    pub prelock_round_bits: f64,
    pub fold_round_bits: f64,
    /// Exact distinct-query sampling bound: `-log2(binom(n-e-1, q) / binom(n, q))`.
    pub sampling_round_bits: f64,
    /// Comparison only: `-q * log2((n-e-1)/n)` for independent draws with replacement.
    /// This is not the protocol's sampler and is not used in either RBR budget.
    pub sampling_independent_round_bits: f64,
    /// Conservative distinct-query bound assuming only `e` (rather than `e+1`) mismatches.
    pub sampling_cons_round_bits: f64,
    pub batch_round_bits: f64,
    pub stage_rbr_bits: f64,
}

/// Aggregate pure RBR security budget across all stages of the RS-BEEP inner IOPP.
#[derive(Clone, Debug, PartialEq)]
pub struct RsBeepBudget {
    pub stages: Vec<RsBeepStageBudget>,
    pub final_msg_len: usize,
    /// Weakest round across all stages, using distinct queries and `e+1` mismatches.
    pub rbr_bits: f64,
    /// Same minimum, using the conservative distinct-query bound with `e` mismatches.
    pub rbr_cons_bits: f64,
}

impl RsBeepConfig {
    fn check_geometry(self, log_cols: usize, log_inv_rate: usize) -> Result<(), CastorError> {
        use CastorError::InvalidParameters;
        if log_cols < 2
            || !matches!(log_inv_rate, 1 | 2)
            || !(1..=8).contains(&self.log_blowup)
            || !(1..=8).contains(&self.log_interleave)
            || self.max_final_log_size == 0
            || self.queries == 0
            || self.cap_log > 8
            || log_cols
                .checked_add(self.log_blowup)
                .is_none_or(|bits| bits >= usize::BITS as usize - 4 || bits > F::BITS)
        {
            return Err(InvalidParameters(
                "invalid RS-BEEP geometry, blowup, or query count",
            ));
        }
        // The static Stage 0 table packs all encoded parameter vectors. The longest
        // point batch sampled by the transcript uses the initial joint message dimension.
        let max_fields = isize::MAX as usize / size_of::<F>();
        let encoded_len = 1usize << (log_cols + self.log_blowup);
        let joint_vars = log_cols + log_inv_rate;
        if encoded_len > max_fields / ((1usize << log_inv_rate) - 1)
            || self.prelock_points > max_fields / joint_vars
            || self.step_tags > max_fields / (joint_vars - 1)
        {
            return Err(InvalidParameters(
                "RS-BEEP table or point batch is too large",
            ));
        }
        Ok(())
    }

    /// Build the multi-stage folding schedule for an incoming joint matrix `c x 2^log_cols`.
    pub(crate) fn stage_plan(
        self,
        log_cols: usize,
        log_inv_rate: usize,
    ) -> Result<Vec<RsBeepStageSpec>, CastorError> {
        self.check_geometry(log_cols, log_inv_rate)?;
        let mut stages = Vec::new();
        let mut terms = 1 + self.prelock_points as u128;
        let mut cur_vec_log = log_cols;
        let mut is_first = true;
        loop {
            let step_interleave = self.log_interleave.min(cur_vec_log - 1);
            let log_row_msg = cur_vec_log - step_interleave;
            let fold_bits = step_interleave + if is_first { log_inv_rate } else { 0 };
            let log_total_msg = log_row_msg + fold_bits;
            let log_codeword_len = log_row_msg + self.log_blowup;
            let n = 1usize << log_codeword_len;
            if n > isize::MAX as usize / (2 * size_of::<Digest>()) {
                return Err(CastorError::InvalidParameters(
                    "RS-BEEP Merkle tree is too large",
                ));
            }
            let d_design = n - (1usize << log_row_msg);
            let radius = johnson_max_radius(n, d_design);
            let list_bound = johnson_list_bound(n, d_design + 1, radius)?;
            if self.prelock_points == 0 && list_bound > 1 {
                return Err(CastorError::InvalidParameters(
                    "RS-BEEP requires a prelock for stages with list bound greater than one",
                ));
            }
            let queries = self.queries.min(n);
            terms += fold_bits as u128 * self.step_tags as u128;
            stages.push(RsBeepStageSpec {
                log_total_msg,
                step_interleave,
                fold_bits,
                log_row_msg,
                log_codeword_len,
                radius,
                list_bound,
                queries,
            });
            cur_vec_log = log_row_msg;
            is_first = false;
            if cur_vec_log <= self.max_final_log_size || cur_vec_log <= 1 {
                break;
            }
            // Each switch appends the new prelocks and the old queried columns to the verifier's terms.
            terms += self.prelock_points as u128 + queries as u128;
        }
        if terms > (isize::MAX as usize / size_of::<RankOneConstraint>()) as u128 {
            return Err(CastorError::InvalidParameters(
                "too many RS-BEEP verifier terms",
            ));
        }
        Ok(stages)
    }

    /// Derive the smallest unified count of distinct queries satisfying
    /// `binom(n-e-1, q) / binom(n, q) <= 2^-rbr_bits` across all stages, with `q` clamped
    /// to each stage's `n` and `e` at its design-distance integer Johnson endpoint.
    pub fn derive_queries(
        self,
        log_cols: usize,
        log_inv_rate: usize,
        rbr_bits: usize,
    ) -> Result<usize, CastorError> {
        if !(1..128).contains(&rbr_bits) {
            return Err(CastorError::InvalidParameters(
                "invalid RBR bit target for RS-BEEP",
            ));
        }
        let plan = self.stage_plan(log_cols, log_inv_rate)?;
        let mut required = 1usize;
        for spec in plan {
            let n = 1usize << spec.log_codeword_len;
            required = required.max(min_without_replacement_queries(
                n,
                spec.radius,
                rbr_bits as f64,
            ));
        }
        Ok(required)
    }

    /// Compute the exact pure RBR security budget across every stage of the RS-BEEP inner IOPP.
    pub fn budget(
        self,
        log_cols: usize,
        log_inv_rate: usize,
    ) -> Result<RsBeepBudget, CastorError> {
        let plan = self.stage_plan(log_cols, log_inv_rate)?;
        let inv_f = (-128.0_f64).exp2();

        let mut stages = Vec::with_capacity(plan.len());
        let mut rbr_bits = f64::INFINITY;
        let mut rbr_cons_bits = f64::INFINITY;

        for (idx, &spec) in plan.iter().enumerate() {
            let n = 1usize << spec.log_codeword_len;
            let k_row = 1usize << spec.log_row_msg;
            let d_true = n - k_row + 1;
            let e = spec.radius;
            let l = spec.list_bound;

            let prelock_round_bits = if l <= 1 {
                f64::INFINITY
            } else {
                let lf = l as f64;
                let log2_err = (0.5 * lf * (lf - 1.0)).log2()
                    + self.prelock_points as f64 * ((spec.log_total_msg as f64).log2() - 128.0);
                (-log2_err).max(0.0)
            };

            let mut fold_round_bits = f64::INFINITY;
            for step in 0..spec.fold_bits {
                let half_vars = spec.log_total_msg - 1 - step;
                let step_bits = beep_balanced_rbr_bits(
                    n,
                    d_true,
                    e,
                    2,
                    half_vars,
                    self.step_tags,
                    2.0 * inv_f,
                )?;
                let eta_bits = if l <= 1 {
                    128.0
                } else {
                    (128.0 - (l as f64).log2()).max(0.0)
                };
                fold_round_bits = fold_round_bits.min(step_bits).min(eta_bits);
            }

            let sampling_round_bits = without_replacement_error_bits(n, e + 1, spec.queries);
            let sampling_independent_round_bits =
                with_replacement_error_bits(n, e + 1, spec.queries);
            let sampling_cons_round_bits = without_replacement_error_bits(n, e, spec.queries);

            let batch_round_bits = if let Some(next) = plan.get(idx + 1) {
                (128.0 - (next.list_bound as f64).log2()).max(0.0)
            } else {
                f64::INFINITY
            };

            // Stage 0 prelock belongs to the outer reduction interface round, included in
            // stage_rbr_bits as well for standalone reporting.
            let stage_rbr_bits = prelock_round_bits
                .min(fold_round_bits)
                .min(sampling_round_bits)
                .min(batch_round_bits);
            let stage_cons_bits = prelock_round_bits
                .min(fold_round_bits)
                .min(sampling_cons_round_bits)
                .min(batch_round_bits);

            rbr_bits = rbr_bits.min(stage_rbr_bits);
            rbr_cons_bits = rbr_cons_bits.min(stage_cons_bits);

            stages.push(RsBeepStageBudget {
                log_codeword_len: spec.log_codeword_len,
                log_row_msg_len: spec.log_row_msg,
                fold_bits: spec.fold_bits,
                radius: e,
                list_bound: l,
                queries: spec.queries,
                prelock_round_bits,
                fold_round_bits,
                sampling_round_bits,
                sampling_independent_round_bits,
                sampling_cons_round_bits,
                batch_round_bits,
                stage_rbr_bits,
            });
        }

        let final_msg_len = 1usize << plan.last().unwrap().log_row_msg;
        Ok(RsBeepBudget {
            stages,
            final_msg_len,
            rbr_bits,
            rbr_cons_bits,
        })
    }

    pub(crate) fn absorb(self, transcript: &mut Transcript) {
        let cfg = [
            self.log_blowup,
            self.log_interleave,
            self.max_final_log_size,
            self.prelock_points,
            self.step_tags,
            self.queries,
            self.cap_log,
        ];
        transcript.absorb(
            b"rs-beep-config",
            &cfg.map(|v| v as u64).map(u64::to_le_bytes).concat(),
        );
    }
}

/// Messages sent in one binary BEEP folding step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BeepFoldStep {
    /// `u_step` pairs `(M_0(z_j), M_1(z_j))` on the two halves.
    pub half_tags: Vec<[F; 2]>,
    /// Quadratic sumcheck message `[g(0), c_2]` for `g(X) = <(1+X)M_0 + X M_1, (1+X)U_0 + X U_1>`.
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

/// Stage proof for each intermediate/final committed RS table (`t >= 1`).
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

/// Complete proof for the RS-BEEP inner IOPP.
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

    /// Serialize in strict interactive transcript order so a single-pass decoder can derive
    /// every stage's query indices (and sibling counts) before reading its opening:
    /// - `stage0_folds`
    /// - for each transition `t -> t+1`: `next.root`, `next.prelocks`, `prev` opening(s), `next.folds`
    /// - terminal: `final_message`, followed by the final stage's opening(s).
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

/// Column-interleaved additive RS codeword table backed by a keyed BLAKE3 Merkle tree.
pub(crate) struct InterleavedRsTable {
    packed: Vec<F>,
    leaf_width: usize,
    log_leaves: usize,
    tree: MerkleTree,
}

impl InterleavedRsTable {
    /// Split each input vector (length `2^ell`) by its high `step_interleave` bits into `2^step_interleave`
    /// rows of length `2^(ell - step_interleave)`, encode each row with `cantor_ntt::encode`, pack
    /// column-interleaved `[col][vec_idx][row_idx]`, and build the Merkle tree.
    pub(crate) fn encode_vectors(
        vectors: &[&[F]],
        step_interleave: usize,
        log_blowup: usize,
    ) -> Self {
        assert!(!vectors.is_empty());
        let vec_len = vectors[0].len();
        assert!(vec_len.is_power_of_two());
        let rows_per_vec = 1usize << step_interleave;
        assert_eq!(vec_len % rows_per_vec, 0);
        let k_row = vec_len / rows_per_vec;
        let n = k_row << log_blowup;
        let leaf_width = vectors.len() * rows_per_vec;

        let mut row_slices = Vec::with_capacity(leaf_width);
        for &vec in vectors {
            assert_eq!(vec.len(), vec_len);
            for row in vec.chunks_exact(k_row) {
                row_slices.push(row);
            }
        }
        // Parallelize across rows up to 16 MiB/row (`n <= 1_048_576`) so medium tables (e.g. k=24)
        // avoid 8× sequential per-row Rayon barriers while preserving separate per-row allocations.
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
        drop(codewords); // The transposed columns are all the tree needs.
        // SAFETY: Every column slot in `packed_uninit` was initialized above.
        let packed = unsafe { assume_init_vec(packed_uninit) };
        let tree = MerkleTree::new(&packed, leaf_width);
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

    pub(crate) fn open(&self, indices: &[usize], cap_log: usize) -> MultiOpening<F> {
        self.tree.open(
            &self.packed,
            self.leaf_width,
            indices,
            cap_log.min(self.log_leaves),
        )
    }
}

/// Rank-1 tensor linear constraint `coeff * ⊗_k [w0_k, w1_k]` tracked by the verifier.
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

    /// Fold the highest variable by `alpha` and scale by `eta0`.
    #[inline]
    fn fold_high_and_scale(&mut self, alpha: F, eta0: F) {
        let [w0, w1] = self.factors.pop().expect("rank-1 constraint underflow");
        self.coeff *= eta0 * (w0 + alpha * (w0 + w1));
    }
}

/// Prover-side RS-BEEP backend holding the static parameter RS Merkle tree `cm_A`.
pub(crate) struct RsBeepBackend {
    pub(crate) verifier: RsBeepVerifier,
    parameters: InterleavedRsTable,
}

/// Compact public verifier key for the RS-BEEP inner IOPP.
#[derive(Clone, Copy)]
pub(crate) struct RsBeepVerifier {
    pub(crate) config: RsBeepConfig,
    pub(crate) log_cols: usize,
    pub(crate) log_inv_rate: usize,
    pub(crate) param_root: Digest,
}

impl RsBeepBackend {
    pub(crate) fn setup(
        config: RsBeepConfig,
        log_cols: usize,
        log_inv_rate: usize,
        spectra: &[F],
    ) -> Result<Self, CastorError> {
        let plan = config.stage_plan(log_cols, log_inv_rate)?;
        let k = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        let num_params = inv_rate - 1;
        if spectra.len() != num_params * k {
            return Err(CastorError::InvalidParameters(
                "spectra length does not match RS-BEEP setup",
            ));
        }
        let param_vecs: Vec<&[F]> = spectra.chunks_exact(k).collect();
        let parameters =
            InterleavedRsTable::encode_vectors(&param_vecs, plan[0].step_interleave, config.log_blowup);
        let param_root = parameters.root();
        Ok(Self {
            verifier: RsBeepVerifier {
                config,
                log_cols,
                log_inv_rate,
                param_root,
            },
            parameters,
        })
    }

    pub(crate) fn commit(&self, spectrum: &[F]) -> InterleavedRsTable {
        let step_int = self.verifier.config.log_interleave.min(self.verifier.log_cols - 1);
        InterleavedRsTable::encode_vectors(&[spectrum], step_int, self.verifier.config.log_blowup)
    }

    /// Execute the RS-BEEP inner IOPP on the constrained linear inner product instance exported by the outer reduction.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prove(
        &self,
        dyn_table: &InterleavedRsTable,
        spectrum: Vec<F>,
        spectra: &[F],
        r: &[F],
        beta: F,
        prelock_points: &[Vec<F>],
        gammas: &[F],
        mut mu: F,
        transcript: &mut Transcript,
    ) -> RsBeepProof {
        let cfg = self.verifier.config;
        let plan = cfg
            .stage_plan(self.verifier.log_cols, self.verifier.log_inv_rate)
            .expect("validated at setup");
        let k = 1usize << self.verifier.log_cols;
        let inv_rate = 1usize << self.verifier.log_inv_rate;

        // Materialize joint message `W = (w; a_2; ...; a_c)` and initial linear weight `u_lin`.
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
            // SAFETY: Every chunk of `msg_uninit` was initialized by `write_slice`.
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
            gammas,
        );

        let mut stage0_folds = Vec::new();
        let mut stage0_dyn_opening = None;
        let mut stage0_param_opening = None;
        let mut stages_proof: Vec<RsBeepStageProof> = Vec::with_capacity(plan.len() - 1);

        let mut cur_table: Option<InterleavedRsTable> = None;
        let mut cur_vars = self.verifier.log_cols + self.verifier.log_inv_rate;

        for (stage_idx, &spec) in plan.iter().enumerate() {
            debug_assert_eq!(cur_vars, spec.log_total_msg);
            let mut folds = Vec::with_capacity(spec.fold_bits);
            let mut alphas = Vec::with_capacity(spec.fold_bits);

            for _ in 0..spec.fold_bits {
                let half_vars = cur_vars - 1;
                let half = 1usize << half_vars;
                let z_pts = sample_points(transcript, b"beep-step-points", cfg.step_tags, half_vars);
                let z_refs: Vec<&[F]> = z_pts.iter().map(Vec::as_slice).collect();

                let (m0, m1) = msg.split_at(half);
                let (u0, u1) = u_vec.split_at(half);
                let (quad, half_tags) = eval_halves_and_quad_step(m0, m1, u0, u1, &z_refs);

                transcript.absorb_fields(b"beep-step-tags", half_tags.as_flattened());
                transcript.absorb_fields(b"beep-step-quad", &quad);
                let alpha = transcript.field(b"beep-fold-alpha");
                alphas.push(alpha);

                let g_alpha = quad[0] + alpha * (mu + quad[1] + alpha * quad[1]);
                let etas = if cfg.step_tags == 0 {
                    vec![F::ONE]
                } else {
                    transcript.fields(b"beep-step-eta", 1 + cfg.step_tags)
                };
                mu = etas[0] * g_alpha;
                for (j, &[t0, t1]) in half_tags.iter().enumerate() {
                    mu += etas[1 + j] * (t0 + alpha * (t0 + t1));
                }

                fold_high_bit_inplace(&mut msg, alpha);
                fold_high_bit_inplace(&mut u_vec, alpha);
                scale_and_add_eq_tables(&mut u_vec, etas[0], &z_refs, &etas[1..]);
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
                // Stage switch t -> t + 1:
                // 1) Commit new table F_{t+1} and pre-lock BEFORE sampling old columns Q_t.
                let next_table = InterleavedRsTable::encode_vectors(
                    &[&msg],
                    next_spec.step_interleave,
                    cfg.log_blowup,
                );
                let next_root = next_table.root();
                transcript.absorb(b"beep-stage-root", &next_root);

                let next_xi =
                    sample_points(transcript, b"beep-stage-prelock-pts", cfg.prelock_points, cur_vars);
                let next_xi_refs: Vec<&[F]> = next_xi.iter().map(Vec::as_slice).collect();
                let next_prelocks = eval_mle_points(&msg, &next_xi_refs);
                transcript.absorb_fields(b"beep-stage-prelocks", &next_prelocks);

                // 2) Round A: sample old-table columns Q_t and absorb authenticated values.
                let q_indices = transcript.sorted_columns(
                    b"beep-stage-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let y_cols = if stage_idx == 0 {
                    let dyn_open = dyn_table.open(&q_indices, cfg.cap_log);
                    let param_open = self.parameters.open(&q_indices, cfg.cap_log);
                    transcript.absorb_opening_values(b"beep-stage0-dyn", &dyn_open);
                    transcript.absorb_opening_values(b"beep-stage0-param", &param_open);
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
                    let open = prev_table.open(&q_indices, cfg.cap_log);
                    transcript.absorb_opening_values(b"beep-stage-opened", &open);
                    let vals = fold_stage_columns(&w_fold, &open.values, 1usize << spec.fold_bits);
                    stages_proof[stage_idx - 1].opening = open;
                    vals
                };

                // 3) Round B (separate independent RBR round): squeeze fresh uniform batching coeffs.
                let lambdas = transcript.fields(
                    b"beep-stage-batch",
                    1 + cfg.prelock_points + q_indices.len(),
                );
                let lambda_prev = lambdas[0];
                let lambda_locks = &lambdas[1..1 + cfg.prelock_points];
                let lambda_cols = &lambdas[1 + cfg.prelock_points..];

                mu = lambda_prev * mu
                    + dot(lambda_locks, &next_prelocks)
                    + dot(lambda_cols, &y_cols);

                scale_and_add_eq_tables(&mut u_vec, lambda_prev, &next_xi_refs, lambda_locks);
                let sparse_entries: Vec<(usize, F)> = q_indices
                    .iter()
                    .copied()
                    .zip(lambda_cols.iter().copied())
                    .collect();
                transpose_encode_sparse_add_into(&sparse_entries, &mut u_vec, cfg.log_blowup);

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
                // Final stage: disclose plaintext `msg`, absorb, then open final queries on last table.
                transcript.absorb_fields(b"beep-final-message", &msg);
                let q_indices = transcript.sorted_columns(
                    b"beep-final-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                if stage_idx == 0 {
                    stage0_dyn_opening = Some(dyn_table.open(&q_indices, cfg.cap_log));
                    stage0_param_opening = Some(self.parameters.open(&q_indices, cfg.cap_log));
                } else {
                    let prev_table = cur_table.as_ref().expect("final stage table present");
                    stages_proof[stage_idx - 1].opening = prev_table.open(&q_indices, cfg.cap_log);
                }
            }
        }

        RsBeepProof {
            stage0_folds,
            stage0_dyn_opening: stage0_dyn_opening.expect("stage 0 dyn opening populated"),
            stage0_param_opening: stage0_param_opening.expect("stage 0 param opening populated"),
            stages: stages_proof,
            final_message: msg.to_vec(),
        }
    }
}

impl RsBeepVerifier {
    pub(crate) fn bind_parameters(&self, transcript: &mut Transcript) {
        self.config.absorb(transcript);
        transcript.absorb(b"rs-beep-param-root", &self.param_root);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify(
        &self,
        spectrum_root: &Digest,
        r: &[F],
        beta: F,
        prelock_points: &[Vec<F>],
        gammas: &[F],
        mut mu: F,
        proof: &RsBeepProof,
        transcript: &mut Transcript,
    ) -> Result<(), CastorError> {
        use CastorError::InvalidProof;
        let cfg = self.config;
        let plan = cfg
            .stage_plan(self.log_cols, self.log_inv_rate)
            .map_err(|_| InvalidProof("RS-BEEP invalid config"))?;
        let inv_rate = 1usize << self.log_inv_rate;

        if proof.stages.len() + 1 != plan.len()
            || proof.stage0_folds.len() != plan[0].fold_bits
            || proof.final_message.len() != 1usize << plan.last().unwrap().log_row_msg
        {
            return Err(InvalidProof("RS-BEEP proof shape"));
        }
        for (stage_proof, &spec) in proof.stages.iter().zip(&plan[1..]) {
            if stage_proof.prelocks.len() != cfg.prelock_points
                || stage_proof.folds.len() != spec.fold_bits
            {
                return Err(InvalidProof("RS-BEEP stage proof shape"));
            }
        }

        // Initial rank-1 linear constraints exported from the outer reduction: gamma_0 * U_beta + sum gamma_t * eq(xi_t).
        let mut terms = Vec::with_capacity(1 + prelock_points.len());
        terms.push(RankOneConstraint::from_beta_point(
            gammas[0],
            r,
            self.log_inv_rate,
            beta,
        ));
        for (pt, &g) in prelock_points.iter().zip(&gammas[1..]) {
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
                if step.half_tags.len() != cfg.step_tags {
                    return Err(InvalidProof("RS-BEEP step tag count"));
                }
                let half_vars = cur_vars - 1;
                let z_pts = sample_points(transcript, b"beep-step-points", cfg.step_tags, half_vars);
                transcript.absorb_fields(b"beep-step-tags", step.half_tags.as_flattened());
                transcript.absorb_fields(b"beep-step-quad", &step.sumcheck);
                let alpha = transcript.field(b"beep-fold-alpha");
                alphas.push(alpha);

                let [g0, c2] = step.sumcheck;
                let g_alpha = g0 + alpha * (mu + c2 + alpha * c2);
                let etas = if cfg.step_tags == 0 {
                    vec![F::ONE]
                } else {
                    transcript.fields(b"beep-step-eta", 1 + cfg.step_tags)
                };
                mu = etas[0] * g_alpha;
                for (j, &[t0, t1]) in step.half_tags.iter().enumerate() {
                    mu += etas[1 + j] * (t0 + alpha * (t0 + t1));
                }

                for term in &mut terms {
                    term.fold_high_and_scale(alpha, etas[0]);
                }
                for (j, pt) in z_pts.iter().enumerate() {
                    terms.push(RankOneConstraint::from_eq(etas[1 + j], pt));
                }
                cur_vars = half_vars;
            }

            alphas.reverse();
            let w_fold = eq_table(&alphas);
            let dyn_width = 1usize << spec.step_interleave;
            let param_width = (inv_rate - 1) * dyn_width;
            let cap = cfg.cap_log.min(spec.log_codeword_len);

            if stage_idx + 1 < plan.len() {
                let next_stage = &proof.stages[stage_idx];
                transcript.absorb(b"beep-stage-root", &next_stage.root);
                let next_xi =
                    sample_points(transcript, b"beep-stage-prelock-pts", cfg.prelock_points, cur_vars);
                transcript.absorb_fields(b"beep-stage-prelocks", &next_stage.prelocks);

                // Round A: sample and verify old stage columns.
                let q_indices = transcript.sorted_columns(
                    b"beep-stage-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let y_cols = if stage_idx == 0 {
                    if !verify(
                        spectrum_root,
                        &q_indices,
                        &proof.stage0_dyn_opening,
                        dyn_width,
                        spec.log_codeword_len,
                        cap,
                    ) || !verify(
                        &self.param_root,
                        &q_indices,
                        &proof.stage0_param_opening,
                        param_width,
                        spec.log_codeword_len,
                        cap,
                    ) {
                        return Err(InvalidProof("RS-BEEP stage 0 authentication"));
                    }
                    transcript.absorb_opening_values(b"beep-stage0-dyn", &proof.stage0_dyn_opening);
                    transcript
                        .absorb_opening_values(b"beep-stage0-param", &proof.stage0_param_opening);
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
                    if !verify(
                        &prev_stage.root,
                        &q_indices,
                        &prev_stage.opening,
                        width,
                        spec.log_codeword_len,
                        cap,
                    ) {
                        return Err(InvalidProof("RS-BEEP stage authentication"));
                    }
                    transcript.absorb_opening_values(b"beep-stage-opened", &prev_stage.opening);
                    fold_stage_columns(&w_fold, &prev_stage.opening.values, width)
                };

                // Round B (separate independent RBR round): squeeze fresh linear batching coeffs.
                let lambdas = transcript.fields(
                    b"beep-stage-batch",
                    1 + cfg.prelock_points + q_indices.len(),
                );
                let lambda_prev = lambdas[0];
                let lambda_locks = &lambdas[1..1 + cfg.prelock_points];
                let lambda_cols = &lambdas[1 + cfg.prelock_points..];

                mu = lambda_prev * mu
                    + dot(lambda_locks, &next_stage.prelocks)
                    + dot(lambda_cols, &y_cols);

                for term in &mut terms {
                    term.coeff *= lambda_prev;
                }
                for (pt, &w) in next_xi.iter().zip(lambda_locks) {
                    terms.push(RankOneConstraint::from_eq(w, pt));
                }
                for (&col_idx, &w) in q_indices.iter().zip(lambda_cols) {
                    let pt = eval_point_for_index(col_idx, cur_vars);
                    terms.push(RankOneConstraint::from_eq(w, &pt));
                }
            } else {
                // Final stage: verify accumulated linear inner product directly on `final_message`.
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

                // Sample final columns on the last committed RS table and compare against local RS encoding.
                let q_indices = transcript.sorted_columns(
                    b"beep-final-queries",
                    spec.queries,
                    1usize << spec.log_codeword_len,
                );
                let y_cols = if stage_idx == 0 {
                    if !verify(
                        spectrum_root,
                        &q_indices,
                        &proof.stage0_dyn_opening,
                        dyn_width,
                        spec.log_codeword_len,
                        cap,
                    ) || !verify(
                        &self.param_root,
                        &q_indices,
                        &proof.stage0_param_opening,
                        param_width,
                        spec.log_codeword_len,
                        cap,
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
                    if !verify(
                        &last_stage.root,
                        &q_indices,
                        &last_stage.opening,
                        width,
                        spec.log_codeword_len,
                        cap,
                    ) {
                        return Err(InvalidProof("RS-BEEP final stage authentication"));
                    }
                    fold_stage_columns(&w_fold, &last_stage.opening.values, width)
                };

                let expected_cw = encode(&proof.final_message, cfg.log_blowup);
                for (&col_idx, &observed) in q_indices.iter().zip(&y_cols) {
                    if observed != expected_cw[col_idx] {
                        return Err(InvalidProof("RS-BEEP final codeword consistency"));
                    }
                }
            }
        }
        Ok(())
    }
}

fn sample_points(
    transcript: &mut Transcript,
    label: &[u8],
    count: usize,
    dims: usize,
) -> Vec<Vec<F>> {
    if count == 0 {
        return Vec::new();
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
    gammas: &[F],
) -> Vec<F> {
    let k = 1usize << log_cols;
    let inv_rate = 1usize << log_inv_rate;
    let total = inv_rate * k;
    let eq_r = eq_table(r);
    let mut beta_pows = Vec::with_capacity(inv_rate);
    let mut bp = gammas[0];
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
        // SAFETY: Every chunk of `u_uninit` was initialized above.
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
        scale_and_add_eq_tables(&mut u_vec, F::ONE, &refs, &gammas[1..]);
    }
    u_vec
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn four_stage_rbr_budget_at_k19() {
        for log_inv_rate in [1usize, 2] {
            let cfg = RsBeepConfig::default();
            assert_eq!(cfg.derive_queries(19, log_inv_rate, 100).unwrap(), 67);
            let budget = cfg.budget(19, log_inv_rate).unwrap();
            assert_eq!(budget.stages.len(), 4);
            assert_eq!(budget.final_msg_len, 128);
            let expected = [
                (19, 16, 3 + log_inv_rate, 338_924, 104_985),
                (16, 13, 3, 42_365, 10_924),
                (13, 10, 3, 5_295, 1_259),
                (10, 7, 3, 661, 140),
            ];
            for (stage, &(ln, lm, fb, exp_e, exp_l)) in budget.stages.iter().zip(&expected) {
                assert_eq!(
                    (
                        stage.log_codeword_len,
                        stage.log_row_msg_len,
                        stage.fold_bits,
                        stage.radius,
                        stage.list_bound,
                        stage.queries
                    ),
                    (ln, lm, fb, exp_e, exp_l, 67)
                );
                let n = 1usize << ln;
                let q = stage.queries;
                let hypergeom_bits = |w| {
                    -(0..q)
                        .map(|i| (n - w - i) as f64 / (n - i) as f64)
                        .product::<f64>()
                        .log2()
                };
                let independent_bits = -(q as f64) * ((n - exp_e - 1) as f64 / n as f64).log2();
                assert!((stage.sampling_round_bits - hypergeom_bits(exp_e + 1)).abs() < 1e-10);
                assert!((stage.sampling_cons_round_bits - hypergeom_bits(exp_e)).abs() < 1e-10);
                assert!((stage.sampling_independent_round_bits - independent_bits).abs() < 1e-10);
                assert!(stage.fold_round_bits >= 108.9);
            }
            assert!((budget.rbr_bits - 100.511543).abs() < 1e-6);
            assert!((budget.rbr_cons_bits - 100.511022).abs() < 1e-6);
            // For the last stage in isolation the finite-population correction saves 3 queries.
            assert_eq!(cfg.derive_queries(10, log_inv_rate, 100).unwrap(), 64);
        }
    }

    #[test]
    fn zero_prelocks_require_singleton_lists() {
        let cfg = RsBeepConfig {
            log_blowup: 1,
            max_final_log_size: 1,
            prelock_points: 0,
            queries: 2,
            ..RsBeepConfig::default()
        };
        // A singleton final stage cannot excuse the first stage's non-singleton list.
        assert!(cfg.stage_plan(5, 1).is_err());
        assert!(cfg.budget(5, 1).is_err());
        assert!(RsBeepBackend::setup(cfg, 5, 1, &[F::ZERO; 32]).is_err());

        // n=4, k=2, e=1, L=1: among six possible pairs, one misses both mismatches,
        // three miss a single mismatch. With independent queries the former error is 1/4.
        let budget = cfg.budget(2, 1).unwrap();
        let stage = budget.stages[0];
        assert_eq!((stage.radius, stage.list_bound), (1, 1));
        assert_eq!(stage.prelock_round_bits, f64::INFINITY);
        assert!((budget.rbr_bits - 6f64.log2()).abs() < 1e-12);
        assert_eq!(budget.rbr_cons_bits, 1.0);
        assert_eq!(stage.sampling_independent_round_bits, 2.0);
        assert_eq!(cfg.derive_queries(2, 1, 100).unwrap(), 3);
        run_roundtrip(2, 1, cfg, 1);
    }

    #[test]
    fn rejects_unrepresentable_table_and_point_counts() {
        let cfg = RsBeepConfig::default();
        for bad in [
            RsBeepConfig {
                max_final_log_size: 0,
                ..cfg
            },
            RsBeepConfig {
                prelock_points: usize::MAX,
                ..cfg
            },
            RsBeepConfig {
                step_tags: usize::MAX,
                ..cfg
            },
        ] {
            assert!(bad.stage_plan(4, 1).is_err());
            assert!(bad.budget(4, 1).is_err());
        }
        // Each encoded vector fits separately, but packing the three parameter vectors does not.
        let log_cols = usize::BITS as usize - 6 - cfg.log_blowup;
        assert!(cfg.stage_plan(log_cols, 2).is_err());
        assert!(cfg.stage_plan(usize::MAX, 1).is_err());
        // The individual tag batch fits, but the accumulated verifier constraints do not.
        let bad = RsBeepConfig {
            step_tags: isize::MAX as usize / size_of::<F>() / 3,
            ..cfg
        };
        assert!(bad.stage_plan(3, 1).is_err());
    }

    fn run_roundtrip(log_cols: usize, log_inv_rate: usize, cfg: RsBeepConfig, exp_stages: usize) {
        let mut rng = StdRng::seed_from_u64(0x5253_4245 ^ ((log_cols as u64) << 8) ^ log_inv_rate as u64);
        let k = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        let spectrum: Vec<F> = (0..k).map(|_| F::random(&mut rng)).collect();
        let spectra: Vec<F> = (0..(inv_rate - 1) * k).map(|_| F::random(&mut rng)).collect();

        let backend = RsBeepBackend::setup(cfg, log_cols, log_inv_rate, &spectra).unwrap();
        let dyn_table = backend.commit(&spectrum);

        let r: Vec<F> = (0..log_cols).map(|_| F::random(&mut rng)).collect();
        let beta = F::random(&mut rng);
        let prelock_points: Vec<Vec<F>> = (0..cfg.prelock_points)
            .map(|_| (0..log_cols + log_inv_rate).map(|_| F::random(&mut rng)).collect())
            .collect();
        let gammas: Vec<F> = (0..1 + cfg.prelock_points)
            .map(|_| F::random(&mut rng))
            .collect();

        // Compute honest mu_lin = gamma_0 * y_beta + sum gamma_t * W(xi_t).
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
        let mu_lin = gammas[0] * y_beta + dot(&gammas[1..], &prelocks);

        let mk_transcript = || {
            let mut t = Transcript::new(b"rs-beep/unit");
            backend.verifier.bind_parameters(&mut t);
            t
        };
        let proof = backend.prove(
            &dyn_table,
            spectrum,
            &spectra,
            &r,
            beta,
            &prelock_points,
            &gammas,
            mu_lin,
            &mut mk_transcript(),
        );
        assert_eq!(proof.stages.len() + 1, exp_stages);
        let mut wire = Vec::new();
        proof.write_bytes(&mut wire);
        assert_eq!(wire.len(), proof.size_bytes());

        backend
            .verifier
            .verify(
                &dyn_table.root(),
                &r,
                beta,
                &prelock_points,
                &gammas,
                mu_lin,
                &proof,
                &mut mk_transcript(),
            )
            .unwrap();

        // Wrong mu_lin is rejected.
        assert!(
            backend
                .verifier
                .verify(
                    &dyn_table.root(),
                    &r,
                    beta,
                    &prelock_points,
                    &gammas,
                    mu_lin + F::ONE,
                    &proof,
                    &mut mk_transcript(),
                )
                .is_err()
        );

        // Tampering final message is rejected.
        let mut bad = proof.clone();
        bad.final_message[0] += F::ONE;
        assert!(
            backend
                .verifier
                .verify(
                    &dyn_table.root(),
                    &r,
                    beta,
                    &prelock_points,
                    &gammas,
                    mu_lin,
                    &bad,
                    &mut mk_transcript(),
                )
                .is_err()
        );
    }

    #[test]
    fn single_and_multi_stage_rs_beep_roundtrips_succeed() {
        // Single stage (T = 1)
        run_roundtrip(
            5,
            1,
            RsBeepConfig {
                max_final_log_size: 3,
                queries: 8,
                cap_log: 1,
                ..RsBeepConfig::default()
            },
            1,
        );
        // Two stages (T = 2) with c = 4 and cap_log = 1
        run_roundtrip(
            7,
            2,
            RsBeepConfig {
                max_final_log_size: 1,
                queries: 6,
                cap_log: 1,
                ..RsBeepConfig::default()
            },
            2,
        );
        // Three stages (T = 3) with c = 2 and cap_log = 0
        run_roundtrip(
            11,
            1,
            RsBeepConfig {
                max_final_log_size: 2,
                queries: 12,
                cap_log: 0,
                ..RsBeepConfig::default()
            },
            3,
        );
    }
}
