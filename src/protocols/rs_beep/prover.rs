//! Prover-side interleaved additive RS table and Protocol 2 folding prover.

use p3_maybe_rayon::prelude::*;

use super::{
    params::RsBeepSchedule,
    proof::{BeepFoldStep, RsBeepProof, RsBeepStageProof},
    verifier::RsBeepVerifier,
};
use crate::{
    CastorError, ChallengeField as F, Transcript,
    algebra::{
        fields::BinaryField,
        multilinear::{
            dot, eq_table, eval_halves_and_quad_step, eval_mle_points, fold_high_bit_inplace,
            scale_and_add_eq_tables,
        },
        ntt::{encode, transpose_encode_sparse_add_into},
    },
    buffer::{assume_init_vec, fill_uninit_slice, huge_uninit_vec, write_slice},
    hash::{Blake3Hash, Digest, HashSpec, TreeDomain},
    protocols::merkle::{MerkleTree, MultiOpening},
    transcript::dedup_queries,
};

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

/// Prover-side inner RS-BEEP backend holding the static Stage-1 multiplier RS Merkle tree.
pub(crate) struct RsBeepBackend<H: HashSpec = Blake3Hash> {
    pub(crate) verifier: RsBeepVerifier,
    parameters: InterleavedRsTable<H>,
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
        InterleavedRsTable::<H>::encode_vectors(
            &[spectrum],
            st0.log_interleave,
            st0.log_blowup,
            domain,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prove(
        &self,
        dyn_table: &InterleavedRsTable<H>,
        spectrum: &[F],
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
            v.extend_from_slice(spectrum);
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
                let z_pts =
                    sample_points(transcript, b"beep-step-points", sched.fold_tags, half_vars);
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
                let next_domain =
                    TreeDomain::inner_dynamic(stage_idx + 1, F::NUM_BYTES, next_width);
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
                let batch_alphas =
                    transcript.fields(b"beep-stage-batch", 1 + sched.prelock_points + raw_q.len());
                let alpha_prev = batch_alphas[0];
                let alpha_locks = &batch_alphas[1..=sched.prelock_points];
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

pub(super) fn sample_points<H: HashSpec>(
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

pub(super) fn fold_stage0_columns(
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

pub(super) fn fold_stage_columns(w_fold: &[F], values: &[F], width: usize) -> Vec<F> {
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
