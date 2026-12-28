//! Compact verifier implementation for single and batch evaluation (`CastorVerifier`).

use std::time::Instant;

use super::{
    CastorVerifier, ProofMode, bind_header,
    commit::JointCommitment,
    eval_beta_linear,
    proof::{BatchCastorProof, BatchOuterOpenings, CastorProof, EvalClaim},
};
use crate::{
    CastorCommitment, CastorError, ChallengeField as F, PcsParams, Transcript, VerifyTimings,
    algebra::{
        fields::BinaryField,
        multilinear::{dot, eq_index, eq_points, eq_table},
        tensor_kernel::{inverse_kernel, selector_values},
    },
    hash::{Digest, HashSpec},
    protocols::{
        merkle::MainOpening,
        rs_beep::{BeepFoldStep, RsBeepProof, RsBeepSchedule},
        sumcheck::{self, CubicMessage},
    },
    transcript::dedup_queries,
};

impl<H: HashSpec> CastorVerifier<H> {
    pub fn params(&self) -> PcsParams {
        self.column.params
    }

    pub fn inner_schedule(&self) -> &RsBeepSchedule {
        &self.inner.schedule
    }

    pub fn param_id(&self) -> Digest {
        self.column.param_id
    }

    pub fn parameter_root(&self) -> Digest {
        self.inner.param_root
    }

    /// Verify a single-table multilinear evaluation proof.
    pub fn verify(
        &self,
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
        proof: &CastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        if point.len() != self.params().ell() {
            return Err(CastorError::InvalidInput(
                "evaluation point has wrong length",
            ));
        }
        let claim = EvalClaim {
            table_idx: 0,
            point,
            value: y,
        };
        self.verify_core(
            ProofMode::Single,
            1,
            &[commitment.root],
            None,
            &[commitment.row_tags.as_slice()],
            &[claim],
            &proof.outer_folds,
            &proof.spectrum_root,
            &proof.inner_prelocks,
            VerifyColumnsRef::Single(&proof.columns),
            &proof.sumcheck,
            &proof.endpoints,
            &proof.inner,
            transcript,
        )
    }

    /// Verify a batch evaluation proof over independent commitments.
    pub fn verify_batch_independent(
        &self,
        commitments: &[&CastorCommitment],
        claims: &[EvalClaim<'_>],
        proof: &BatchCastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        if commitments.is_empty() || claims.is_empty() {
            return Err(CastorError::InvalidInput(
                "verify_batch_independent requires at least one commitment and claim",
            ));
        }
        let BatchOuterOpenings::Independent(ref openings) = proof.columns else {
            return Err(CastorError::InvalidProof(
                "expected independent outer column openings",
            ));
        };
        if openings.len() != commitments.len() {
            return Err(CastorError::InvalidProof("outer opening count mismatch"));
        }
        let roots: Vec<Digest> = commitments.iter().map(|c| c.root).collect();
        let row_tags: Vec<&[F]> = commitments.iter().map(|c| c.row_tags.as_slice()).collect();
        self.verify_core(
            ProofMode::BatchIndependent,
            commitments.len(),
            &roots,
            None,
            &row_tags,
            claims,
            &proof.outer_folds,
            &proof.spectrum_root,
            &proof.inner_prelocks,
            VerifyColumnsRef::Independent(openings),
            &proof.sumcheck,
            &proof.endpoints,
            &proof.inner,
            transcript,
        )
    }

    /// Verify a batch evaluation proof over a single-tree joint commitment.
    pub fn verify_batch_joint(
        &self,
        commitment: &JointCommitment,
        claims: &[EvalClaim<'_>],
        proof: &BatchCastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        if commitment.num_tables == 0
            || commitment.row_tags.len() != commitment.num_tables
            || claims.is_empty()
        {
            return Err(CastorError::InvalidInput(
                "invalid joint commitment or claims",
            ));
        }
        let BatchOuterOpenings::Joint(ref opening) = proof.columns else {
            return Err(CastorError::InvalidProof(
                "expected joint outer column opening",
            ));
        };
        let row_tags: Vec<&[F]> = commitment.row_tags.iter().map(Vec::as_slice).collect();
        self.verify_core(
            ProofMode::BatchJoint,
            commitment.num_tables,
            &[],
            Some(commitment.root),
            &row_tags,
            claims,
            &proof.outer_folds,
            &proof.spectrum_root,
            &proof.inner_prelocks,
            VerifyColumnsRef::Joint(opening),
            &proof.sumcheck,
            &proof.endpoints,
            &proof.inner,
            transcript,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_core(
        &self,
        mode: ProofMode,
        b_count: usize,
        indep_roots: &[Digest],
        joint_root: Option<Digest>,
        row_tags: &[&[F]],
        claims: &[EvalClaim<'_>],
        outer_folds: &[BeepFoldStep],
        spectrum_root: &Digest,
        inner_prelocks: &[F],
        columns: VerifyColumnsRef<'_>,
        sumcheck: &[CubicMessage],
        endpoints: &[F],
        inner: &RsBeepProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        use CastorError::{InvalidInput, InvalidProof};
        let params = self.params();
        let h = params.rows();
        let log_h = params.log_rows();
        let mu2 = params.log_cols();
        let nu = params.log_inv_rate();
        let c = params.inv_rate();
        let t = params.num_outer_tags();
        let t_fold = params.outer_fold_tags();
        let u_in = self.inner.schedule.prelock_points;

        for cl in claims {
            if cl.table_idx >= b_count || cl.point.len() != params.ell() {
                return Err(InvalidInput("invalid evaluation claim"));
            }
        }
        for &tags in row_tags {
            if tags.len() != t * h {
                return Err(InvalidProof("outer commitment row_tags length"));
            }
        }

        let padded_blocks = b_count.next_power_of_two();
        let a_blk = padded_blocks.ilog2() as usize;
        let h0 = h * padded_blocks;
        let a = h0.ilog2() as usize;

        if outer_folds.len() != a
            || inner_prelocks.len() != u_in
            || sumcheck.len() != mu2
            || endpoints.len() != c
        {
            return Err(InvalidProof("castor proof shape"));
        }

        let mut all_zetas = Vec::with_capacity(b_count);
        let mut ell_0s = Vec::with_capacity(b_count);
        match mode {
            ProofMode::Single | ProofMode::BatchIndependent => {
                for root in indep_roots {
                    let (zetas, ell_0) = self.column.outer_ood::<H>(root);
                    all_zetas.push(zetas);
                    ell_0s.push(ell_0);
                }
            }
            ProofMode::BatchJoint => {
                let root = joint_root.unwrap();
                for b in 0..b_count {
                    let (zetas, ell_0) = self.column.joint_ood::<H>(b_count, &root, b);
                    all_zetas.push(zetas);
                    ell_0s.push(ell_0);
                }
            }
        }

        bind_header(
            transcript,
            &self.column.param_id,
            mode,
            b_count,
            indep_roots,
            joint_root,
            row_tags,
            &ell_0s,
            claims,
        );

        let start = Instant::now();
        let n_alpha = claims.len();
        let n_lam = b_count * h;
        let n_eta = b_count * t;
        let init_comb = transcript.fields(b"init-comb", n_alpha + n_lam + n_eta);
        let alphas = &init_comb[..n_alpha];
        let lambdas = &init_comb[n_alpha..n_alpha + n_lam];
        let etas = &init_comb[n_alpha + n_lam..];

        let mut s_cur = F::ZERO;
        for (j, cl) in claims.iter().enumerate() {
            s_cur += alphas[j] * cl.value;
        }
        for b in 0..b_count {
            let lam_b = &lambdas[b * h..(b + 1) * h];
            let eta_b = &etas[b * t..(b + 1) * t];
            let tags_b = row_tags[b];
            for (l, &e_val) in eta_b.iter().enumerate() {
                s_cur += e_val * dot(lam_b, &tags_b[l * h..(l + 1) * h]);
            }
        }

        // Replay `a` virtual row folds, recording `(r_fold, sigma_0, fold_terms)` for O(a * t_fold) evaluation.
        let mut r_folds = Vec::with_capacity(a);
        let mut sigma0s = Vec::with_capacity(a);
        // Each fold term: `(round_idx, sigma_tau, xi_row, xi_col)`.
        let mut fold_terms: Vec<(usize, F, Vec<F>, Vec<F>)> = Vec::with_capacity(a * t_fold);

        for (round, step) in outer_folds.iter().enumerate() {
            if step.half_tags.len() != t_fold {
                return Err(InvalidProof("outer fold tag count"));
            }
            let half_row_bits = a - 1 - round;
            let d_vars = half_row_bits + mu2;
            let xi_flat = transcript.fields(b"outer-fold-xi", t_fold * d_vars);
            transcript.absorb_fields(b"outer-fold-tags", step.half_tags.as_flattened());
            transcript.absorb_fields(b"outer-fold-quad", &step.sumcheck);
            let r_fold = transcript.field(b"outer-fold-r");

            let [g0, g2] = step.sumcheck;
            let g_r = g0 + r_fold * (s_cur + g2 + r_fold * g2);
            let sigmas = transcript.fields(b"outer-fold-sigma", 1 + t_fold);

            s_cur = sigmas[0] * g_r;
            for (tau, &[b0, b1]) in step.half_tags.iter().enumerate() {
                s_cur += sigmas[1 + tau] * (b0 + r_fold * (b0 + b1));
            }
            r_folds.push(r_fold);
            sigma0s.push(sigmas[0]);

            for (tau, xi_pt) in xi_flat.chunks_exact(d_vars).enumerate() {
                let (xi_row, xi_col) = xi_pt.split_at(half_row_bits);
                fold_terms.push((round, sigmas[1 + tau], xi_row.to_vec(), xi_col.to_vec()));
            }
        }
        let outer_fold_time = start.elapsed();

        // Step 3: spectrum root + inner prelocks.
        transcript.absorb(b"spectrum-root", spectrum_root);
        let xi_pts = if u_in == 0 {
            Vec::new()
        } else {
            let dims = mu2 + nu;
            let flat = transcript.fields(b"inner-prelock-points", u_in * dims);
            transcript.absorb_fields(b"inner-prelocks", inner_prelocks);
            flat.chunks_exact(dims).map(<[F]>::to_vec).collect()
        };

        // Step 4: ordered distinct without-replacement outer column queries `Q`.
        let raw_q = transcript.columns_without_replacement(
            b"main-columns",
            params.num_queries(),
            params.encoded_cols(),
        );
        let (unique_q, pos_map) = dedup_queries(&raw_q);

        let start = Instant::now();
        match columns {
            VerifyColumnsRef::Single(opening) => {
                self.column
                    .verify_columns::<H>(&indep_roots[0], &unique_q, opening)?;
            }
            VerifyColumnsRef::Independent(openings) => {
                for (b, opening) in openings.iter().enumerate() {
                    self.column
                        .verify_columns::<H>(&indep_roots[b], &unique_q, opening)?;
                }
            }
            VerifyColumnsRef::Joint(opening) => {
                self.column.verify_joint_columns::<H>(
                    &joint_root.unwrap(),
                    b_count,
                    &unique_q,
                    opening,
                )?;
            }
        }
        let main_auth_time = start.elapsed();

        let tau = transcript.field(b"selector-tau");

        // Compute row-folding weights `w_row_all = eq(r_folds_rev)` and fold opened columns.
        let mut r_rev = r_folds.clone();
        r_rev.reverse();
        let r_row_rev = &r_rev[..log_h];
        let r_blk_rev = &r_rev[log_h..];
        debug_assert_eq!(r_blk_rev.len(), a_blk);
        let w_row_inner = eq_table(r_row_rev);
        let blk_weights: Vec<F> = (0..b_count).map(|b| eq_index(r_blk_rev, b)).collect();

        let mut c_star_unique = F::zero_vec(unique_q.len());
        match columns {
            VerifyColumnsRef::Single(opening) => {
                for (u, col) in opening.values.chunks_exact(h).enumerate() {
                    c_star_unique[u] = dot(&w_row_inner, col);
                }
            }
            VerifyColumnsRef::Independent(openings) => {
                for (b, opening) in openings.iter().enumerate() {
                    let bw = blk_weights[b];
                    for (u, col) in opening.values.chunks_exact(h).enumerate() {
                        c_star_unique[u] += bw * dot(&w_row_inner, col);
                    }
                }
            }
            VerifyColumnsRef::Joint(opening) => {
                let joint_width = b_count * h;
                for (u, jcol) in opening.values.chunks_exact(joint_width).enumerate() {
                    let mut acc = F::ZERO;
                    for b in 0..b_count {
                        acc += blk_weights[b] * dot(&w_row_inner, &jcol[b * h..(b + 1) * h]);
                    }
                    c_star_unique[u] = acc;
                }
            }
        }

        let mut s_sc_0 = F::ZERO;
        let mut tau_pow = F::ONE;
        for &u_idx in &pos_map {
            s_sc_0 += tau_pow * c_star_unique[u_idx];
            tau_pow *= tau;
        }
        s_sc_0 += tau_pow * s_cur;

        // Step 5: cubic sumcheck reduction and endpoint identity check.
        let (final_sum, r) = sumcheck::reduce(sumcheck, s_sc_0, transcript);

        let start = Instant::now();
        let (selectors, tau_q) = selector_values(&r, c, &raw_q, tau);
        debug_assert_eq!(tau_q, tau_pow);

        // Suffix products of `sigma_0`: `suffix[i] = prod_{k=i..a} sigma0s[k]`.
        let mut suffix_sigma0 = vec![F::ONE; a + 1];
        for i in (0..a).rev() {
            suffix_sigma0[i] = suffix_sigma0[i + 1] * sigma0s[i];
        }
        let all_sigma0 = suffix_sigma0[0];

        // Evaluate `w_hat_star(r) = <w^*, F^{-1} chi_r> = sum_m u_m * inverse_kernel(p_m, r)`.
        let mut w_hat_star_r = F::ZERO;
        for (j, cl) in claims.iter().enumerate() {
            let bw = blk_weights[cl.table_idx];
            let rw = eq_points(&cl.point[..log_h], r_row_rev);
            let u_m = all_sigma0 * alphas[j] * bw * rw;
            w_hat_star_r += u_m * inverse_kernel(&cl.point[log_h..], &r);
        }
        for b in 0..b_count {
            let bw = blk_weights[b];
            let lam_dot = dot(&lambdas[b * h..(b + 1) * h], &w_row_inner);
            let eta_b = &etas[b * t..(b + 1) * t];
            for (l, &e_val) in eta_b.iter().enumerate() {
                let u_m = all_sigma0 * bw * e_val * lam_dot;
                w_hat_star_r += u_m * inverse_kernel(&all_zetas[b][l], &r);
            }
        }
        for (round, sigma_tau, xi_row, xi_col) in &fold_terms {
            let rem_bits = a - 1 - *round;
            let rw = eq_points(xi_row, &r_rev[..rem_bits]);
            let u_m = suffix_sigma0[*round + 1] * *sigma_tau * rw;
            w_hat_star_r += u_m * inverse_kernel(xi_col, &r);
        }
        let selector_time = start.elapsed();

        let combined = selectors[0] + dot(&selectors[1..], &endpoints[1..]) + tau_q * w_hat_star_r;
        if final_sum != endpoints[0] * combined {
            return Err(InvalidProof("cubic sumcheck evaluation"));
        }

        // Step 6: handoff to inner RS-BEEP verifier.
        let start = Instant::now();
        transcript.absorb_fields(b"cubic-endpoint-values", endpoints);
        let beta = transcript.field(b"inner-beta");
        let y_beta = eval_beta_linear(endpoints, beta);
        let sigmas_prime = if u_in == 0 {
            vec![F::ONE]
        } else {
            transcript.fields(b"inner-lin-sigma-prime", 1 + u_in)
        };
        let v_lin = sigmas_prime[0] * y_beta + dot(&sigmas_prime[1..], inner_prelocks);
        self.inner.verify::<H>(
            spectrum_root,
            &r,
            beta,
            &xi_pts,
            &sigmas_prime,
            v_lin,
            inner,
            transcript,
        )?;
        let inner_time = start.elapsed();

        Ok(VerifyTimings {
            outer_row_folds: outer_fold_time,
            main_authentication: main_auth_time,
            selector_lookup: selector_time,
            inner_verification: inner_time,
        })
    }
}

#[derive(Clone, Copy)]
enum VerifyColumnsRef<'a> {
    Single(&'a MainOpening<F>),
    Independent(&'a [MainOpening<F>]),
    Joint(&'a MainOpening<F>),
}
