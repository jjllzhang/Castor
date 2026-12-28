//! Compact RS-BEEP verifier with `O(q_S * K_S)` direct terminal point evaluation.

use super::{
    params::RsBeepSchedule,
    proof::RsBeepProof,
    prover::{fold_stage_columns, fold_stage0_columns, sample_points},
};
use crate::{
    CastorError, ChallengeField as F, Transcript,
    algebra::{
        fields::BinaryField,
        multilinear::{dot, eq_table, tensor_product_scaled_add_into},
        ntt::{eval_at_index, eval_point_for_index},
    },
    hash::{Digest, HashSpec, TreeDomain},
    protocols::merkle::verify,
    transcript::dedup_queries,
};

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

/// Compact public verifier key for RS-BEEP.
#[derive(Clone)]
pub(crate) struct RsBeepVerifier {
    pub(crate) schedule: RsBeepSchedule,
    pub(crate) log_cols: usize,
    pub(crate) log_inv_rate: usize,
    pub(crate) param_root: Digest,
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
                let z_pts =
                    sample_points(transcript, b"beep-step-points", sched.fold_tags, half_vars);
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
                let mut scratch = F::zero_vec(final_len);
                for term in &terms {
                    debug_assert_eq!(term.factors.len(), cur_vars);
                    tensor_product_scaled_add_into(
                        &mut u_final,
                        &mut scratch,
                        term.coeff,
                        &term.factors,
                    );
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
