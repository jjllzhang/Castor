//! Prover implementation for single and batch evaluation (`CastorPcs`).

use std::time::Instant;

use rand::Rng;

use super::{
    CastorPcs, CastorVerifier, ProofMode, bind_header,
    commit::{
        Code, JointCommitment, JointCommitmentData, OpenAux, compute_param_id, sample_spectra,
    },
    eval_beta_linear,
    proof::{BatchCastorProof, BatchOuterOpenings, CastorProof, EvalClaim},
};
use crate::{
    CastorCommitment, CastorError, ChallengeField as F, CommitTimings, CommitmentData,
    DetachedCommitmentData, EvalTimings, PcsParams, Transcript, VerifyTimings,
    algebra::{
        fields::BinaryField,
        multilinear::{
            dot, eq_table, eval_mle_points, evaluate_rows_at_points, fold_rows_half,
            fold_stacked_rows_half,
        },
        qa::forward_transform,
        tensor_kernel::{add_scaled_inverse_kernels, selector_tables},
    },
    buffer::AlignedBuf,
    hash::{Digest, HashSpec},
    protocols::{
        rs_beep::{BeepFoldStep, RsBeepBackend, RsBeepSchedule},
        sumcheck,
    },
    transcript::dedup_queries,
};

impl<H: HashSpec> CastorPcs<H> {
    pub fn setup(
        params: PcsParams,
        inner: RsBeepSchedule,
        rng: &mut impl Rng,
    ) -> Result<Self, CastorError> {
        Self::from_spectra(params, inner, sample_spectra(params, rng))
    }

    pub fn from_spectra(
        params: PcsParams,
        inner: RsBeepSchedule,
        spectra: Vec<F>,
    ) -> Result<Self, CastorError> {
        let backend =
            RsBeepBackend::<H>::setup(inner, params.log_cols(), params.log_inv_rate(), &spectra)?;
        let param_id = compute_param_id::<H>(
            params,
            &backend.verifier.schedule,
            &spectra,
            &backend.verifier.param_root,
        );
        let code = Code::new(params, spectra, param_id)?;
        Ok(Self { code, backend })
    }

    pub fn params(&self) -> PcsParams {
        self.code.verifier.params
    }

    pub fn inner_schedule(&self) -> &RsBeepSchedule {
        &self.backend.verifier.schedule
    }

    pub fn param_id(&self) -> Digest {
        self.code.verifier.param_id
    }

    pub fn parameter_root(&self) -> Digest {
        self.backend.verifier.param_root
    }

    pub fn verifier(&self) -> CastorVerifier<H> {
        CastorVerifier {
            column: self.code.verifier,
            inner: self.backend.verifier.clone(),
            _hash: core::marker::PhantomData,
        }
    }

    /// Pure online binary QA parity encoding without Merkle hashing (for code encoding benchmarks).
    pub fn encode_parity_only(&self, witness: &[F]) -> Result<AlignedBuf<F>, CastorError> {
        self.code.encode_parity_only(witness)
    }

    pub fn commit(
        &self,
        witness: Vec<F>,
    ) -> Result<(CastorCommitment, CommitmentData<H>), CastorError> {
        let (cm, data, _) = self.commit_with_timings(witness)?;
        Ok((cm, data))
    }

    pub fn commit_with_timings(
        &self,
        witness: Vec<F>,
    ) -> Result<(CastorCommitment, CommitmentData<H>, CommitTimings), CastorError> {
        self.code.commit_with_timings::<H>(witness)
    }

    /// Commit to a borrowed witness slice without cloning it into the returned prover state.
    pub fn commit_detached_with_timings(
        &self,
        witness: &[F],
    ) -> Result<(CastorCommitment, DetachedCommitmentData<H>, CommitTimings), CastorError> {
        self.code.commit_detached_with_timings::<H>(witness)
    }

    pub fn commit_joint(
        &self,
        witnesses: Vec<Vec<F>>,
    ) -> Result<(JointCommitment, JointCommitmentData<H>), CastorError> {
        let (cm, data, _) = self.commit_joint_with_timings(witnesses)?;
        Ok((cm, data))
    }

    pub fn commit_joint_with_timings(
        &self,
        witnesses: Vec<Vec<F>>,
    ) -> Result<(JointCommitment, JointCommitmentData<H>, CommitTimings), CastorError> {
        self.code.commit_joint_with_timings::<H>(witnesses)
    }

    /// Verify `Open(pp, cm; f, aux)`.
    pub fn open_verify(
        &self,
        commitment: &CastorCommitment,
        witness: &[F],
        aux: &OpenAux,
        radius: usize,
    ) -> Result<(), CastorError> {
        self.code.verify_open::<H>(commitment, witness, aux, radius)
    }

    /// Verify block `block_idx` of a single-tree joint commitment `Open`.
    pub fn open_verify_joint(
        &self,
        commitment: &JointCommitment,
        block_idx: usize,
        witness: &[F],
        aux: &OpenAux,
        radius: usize,
    ) -> Result<(), CastorError> {
        self.code
            .verify_open_joint::<H>(commitment, block_idx, witness, aux, radius)
    }

    /// Single-table multilinear evaluation proof against a detached commitment and borrowed witness.
    pub fn eval_detached(
        &self,
        data: &DetachedCommitmentData<H>,
        witness: &[F],
        point: &[F],
        transcript: &mut Transcript<H>,
    ) -> Result<(F, CastorProof, EvalTimings), CastorError> {
        self.code.check_detached_data(data)?;
        self.code.check_witness(witness)?;
        if point.len() != self.params().ell() {
            return Err(CastorError::InvalidInput(
                "evaluation point has wrong length",
            ));
        }
        let rows = self.params().rows();
        let (row_pt, col_pt) = point.split_at(self.params().log_rows());
        let row_evals = evaluate_rows_at_points(witness, rows, &[col_pt]);
        let y = dot(&eq_table(row_pt), &row_evals);

        let claim = EvalClaim {
            table_idx: 0,
            point,
            value: y,
        };
        let (batch_proof, timings) = self.prove_core(
            ProofMode::Single,
            &[witness],
            &[&data.row_tags],
            &[data.ell_0],
            &[data.root()],
            None,
            &[claim],
            Some(&row_evals),
            |unique_q| BatchOuterOpenings::Joint(data.open_columns(witness, unique_q)),
            transcript,
        );
        let BatchOuterOpenings::Joint(columns) = batch_proof.columns else {
            unreachable!()
        };
        Ok((
            y,
            CastorProof {
                outer_folds: batch_proof.outer_folds,
                spectrum_root: batch_proof.spectrum_root,
                inner_prelocks: batch_proof.inner_prelocks,
                columns,
                sumcheck: batch_proof.sumcheck,
                endpoints: batch_proof.endpoints,
                inner: batch_proof.inner,
            },
            timings,
        ))
    }

    /// Single-table multilinear evaluation proof.
    pub fn eval(
        &self,
        data: &CommitmentData<H>,
        point: &[F],
        transcript: &mut Transcript<H>,
    ) -> Result<(F, CastorProof, EvalTimings), CastorError> {
        self.code.check_data(data)?;
        if point.len() != self.params().ell() {
            return Err(CastorError::InvalidInput(
                "evaluation point has wrong length",
            ));
        }
        let rows = self.params().rows();
        let (row_pt, col_pt) = point.split_at(self.params().log_rows());
        let row_evals = evaluate_rows_at_points(&data.witness, rows, &[col_pt]);
        let y = dot(&eq_table(row_pt), &row_evals);

        let claim = EvalClaim {
            table_idx: 0,
            point,
            value: y,
        };
        let (batch_proof, timings) = self.prove_core(
            ProofMode::Single,
            &[&data.witness],
            &[&data.row_tags],
            &[data.ell_0],
            &[data.root()],
            None,
            &[claim],
            Some(&row_evals),
            |unique_q| BatchOuterOpenings::Joint(data.open_columns(unique_q)),
            transcript,
        );
        let BatchOuterOpenings::Joint(columns) = batch_proof.columns else {
            unreachable!()
        };
        Ok((
            y,
            CastorProof {
                outer_folds: batch_proof.outer_folds,
                spectrum_root: batch_proof.spectrum_root,
                inner_prelocks: batch_proof.inner_prelocks,
                columns,
                sumcheck: batch_proof.sumcheck,
                endpoints: batch_proof.endpoints,
                inner: batch_proof.inner,
            },
            timings,
        ))
    }

    /// Batch evaluation of `p` claims across `B` independent commitments.
    pub fn batch_eval_independent(
        &self,
        tables: &[&CommitmentData<H>],
        claims: &[EvalClaim<'_>],
        transcript: &mut Transcript<H>,
    ) -> Result<(BatchCastorProof, EvalTimings), CastorError> {
        if tables.is_empty() || claims.is_empty() {
            return Err(CastorError::InvalidInput(
                "batch_eval requires at least one table and one claim",
            ));
        }
        for t in tables {
            self.code.check_data(t)?;
        }
        for c in claims {
            if c.table_idx >= tables.len() || c.point.len() != self.params().ell() {
                return Err(CastorError::InvalidInput("invalid batch evaluation claim"));
            }
        }
        let witnesses: Vec<&[F]> = tables.iter().map(|t| t.witness.as_slice()).collect();
        let row_tags: Vec<&[F]> = tables.iter().map(|t| t.row_tags.as_slice()).collect();
        let ell_0s: Vec<Digest> = tables.iter().map(|t| t.ell_0).collect();
        let roots: Vec<Digest> = tables.iter().map(|t| t.root()).collect();

        Ok(self.prove_core(
            ProofMode::BatchIndependent,
            &witnesses,
            &row_tags,
            &ell_0s,
            &roots,
            None,
            claims,
            None,
            |unique_q| {
                BatchOuterOpenings::Independent(
                    tables.iter().map(|t| t.open_columns(unique_q)).collect(),
                )
            },
            transcript,
        ))
    }

    /// Batch evaluation for a single-tree joint commitment sharing ONE outer Merkle multiproof.
    pub fn batch_eval_joint(
        &self,
        data: &JointCommitmentData<H>,
        claims: &[EvalClaim<'_>],
        transcript: &mut Transcript<H>,
    ) -> Result<(BatchCastorProof, EvalTimings), CastorError> {
        self.code.check_joint_data(data)?;
        if claims.is_empty() {
            return Err(CastorError::InvalidInput(
                "batch_eval_joint requires at least one claim",
            ));
        }
        let b_count = data.num_tables();
        for c in claims {
            if c.table_idx >= b_count || c.point.len() != self.params().ell() {
                return Err(CastorError::InvalidInput("invalid joint batch claim"));
            }
        }
        let witnesses: Vec<&[F]> = data.witnesses.iter().map(Vec::as_slice).collect();
        let row_tags: Vec<&[F]> = data.row_tags.iter().map(Vec::as_slice).collect();
        Ok(self.prove_core(
            ProofMode::BatchJoint,
            &witnesses,
            &row_tags,
            &data.ell_0s,
            &[],
            Some(data.root()),
            claims,
            None,
            |unique_q| BatchOuterOpenings::Joint(data.open_columns(unique_q)),
            transcript,
        ))
    }

    pub fn verify(
        &self,
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
        proof: &CastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        self.verifier()
            .verify(commitment, point, y, proof, transcript)
    }

    pub fn verify_batch_independent(
        &self,
        commitments: &[&CastorCommitment],
        claims: &[EvalClaim<'_>],
        proof: &BatchCastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        self.verifier()
            .verify_batch_independent(commitments, claims, proof, transcript)
    }

    pub fn verify_batch_joint(
        &self,
        commitment: &JointCommitment,
        claims: &[EvalClaim<'_>],
        proof: &BatchCastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        self.verifier()
            .verify_batch_joint(commitment, claims, proof, transcript)
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_core<OpenFn>(
        &self,
        mode: ProofMode,
        witnesses: &[&[F]],
        row_tags: &[&[F]],
        ell_0s: &[Digest],
        indep_roots: &[Digest],
        joint_root: Option<Digest>,
        claims: &[EvalClaim<'_>],
        precomputed_single_row_eval: Option<&[F]>,
        open_fn: OpenFn,
        transcript: &mut Transcript<H>,
    ) -> (BatchCastorProof, EvalTimings)
    where
        OpenFn: Fn(&[usize]) -> BatchOuterOpenings,
    {
        let params = self.params();
        let h = params.rows();
        let log_h = params.log_rows();
        let cols = params.cols();
        let mu2 = params.log_cols();
        let nu = params.log_inv_rate();
        let c = params.inv_rate();
        let t = params.num_outer_tags();
        let t_fold = params.outer_fold_tags();
        let u_in = self.backend.verifier.schedule.prelock_points;

        let b_count = witnesses.len();
        let padded_blocks = b_count.next_power_of_two();
        let h0 = h * padded_blocks;
        let a = h0.ilog2() as usize;

        // Derive commit-phase OOD points for every table.
        let mut all_zetas: Vec<Vec<Vec<F>>> = Vec::with_capacity(b_count);
        for b in 0..b_count {
            let (zetas, ell_0_check) = match mode {
                ProofMode::Single | ProofMode::BatchIndependent => {
                    self.code.verifier.outer_ood::<H>(&indep_roots[b])
                }
                ProofMode::BatchJoint => {
                    self.code
                        .verifier
                        .joint_ood::<H>(b_count, &joint_root.unwrap(), b)
                }
            };
            debug_assert_eq!(ell_0_check, ell_0s[b]);
            all_zetas.push(zetas);
        }

        // First-round binding: param_id, mode, (B, p), ordered commitments + ell_{0,b}, claims.
        bind_header(
            transcript,
            &self.code.verifier.param_id,
            mode,
            b_count,
            indep_roots,
            joint_root,
            row_tags,
            ell_0s,
            claims,
        );

        // Step 1: initial linear combination challenges sampled together in one Fiat-Shamir round.
        let fold_start = Instant::now();
        let n_alpha = claims.len();
        let n_lam = b_count * h;
        let n_eta = b_count * t;
        let init_comb = transcript.fields(b"init-comb", n_alpha + n_lam + n_eta);
        let alphas = &init_comb[..n_alpha];
        let lambdas = &init_comb[n_alpha..n_alpha + n_lam];
        let etas = &init_comb[n_alpha + n_lam..];

        // Compute initial claim s^{(0)} = sum alpha_j y_j + sum_b lambda_b^T U_b eta_b.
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

        // Rank-1 representation of W^{(i)}: each term is `(u_row: Vec<F> of len H_i, col_pt: Vec<F>, E_eval: Vec<F> of len H_i)`.
        struct CachedTerm {
            u_row: Vec<F>,
            col_pt: Vec<F>,
            e_eval: Vec<F>,
        }

        let mut terms: Vec<CachedTerm> =
            Vec::with_capacity(claims.len() + b_count * t + a * t_fold);

        // Populate commit OOD terms (`e_eval` filled across all `B` blocks in round 0 when `B > 1`).
        for b in 0..b_count {
            let lam_b = &lambdas[b * h..(b + 1) * h];
            let eta_b = &etas[b * t..(b + 1) * t];
            let tags_b = row_tags[b];
            for (l, &e_val) in eta_b.iter().enumerate() {
                let mut u_row = F::zero_vec(h0);
                let mut e_eval = F::zero_vec(h0);
                for r_idx in 0..h {
                    u_row[b * h + r_idx] = e_val * lam_b[r_idx];
                    e_eval[b * h + r_idx] = tags_b[l * h + r_idx];
                }
                terms.push(CachedTerm {
                    u_row,
                    col_pt: all_zetas[b][l].clone(),
                    e_eval,
                });
            }
        }

        let mut outer_folds = Vec::with_capacity(a);
        let x_cur = if a == 0 {
            // Single row (B == 1, h == 1): no row folds needed!
            for (j, cl) in claims.iter().enumerate() {
                let col_pt = &cl.point[log_h..];
                terms.push(CachedTerm {
                    u_row: vec![alphas[j]],
                    col_pt: col_pt.to_vec(),
                    e_eval: vec![cl.value],
                });
            }
            witnesses[0].to_vec()
        } else {
            let mut folded: Option<Vec<F>> = None;
            // Step 2: `a = log(H_0)` virtual row folds.
            for round in 0..a {
                let h_cur = h0 >> round;
                let half_h = h_cur >> 1;
                let half_row_bits = a - 1 - round;
                let d_vars = half_row_bits + mu2;

                let xi_flat = transcript.fields(b"outer-fold-xi", t_fold * d_vars);
                let xi_pts: Vec<&[F]> = xi_flat.chunks_exact(d_vars).collect();
                let xi_row_pts: Vec<&[F]> = xi_pts.iter().map(|p| &p[..half_row_bits]).collect();
                let xi_col_pts: Vec<&[F]> = xi_pts.iter().map(|p| &p[half_row_bits..]).collect();

                // Compute `E_new[tau] = X^{(round)} * chi_{xi_col[tau]}` across all `H_cur` rows
                // (and at round 0, fuse claim & cross-block commit OOD evaluations in ONE pass per table!).
                let new_e_evals: Vec<Vec<F>> = if round == 0 {
                    let mut claim_e_full: Vec<Vec<F>> =
                        (0..claims.len()).map(|_| F::zero_vec(h0)).collect();
                    let mut stacked_xi_e: Vec<Vec<F>> =
                        (0..t_fold).map(|_| F::zero_vec(h0)).collect();

                    for b_cur in 0..b_count {
                        let mut pts_for_b: Vec<&[F]> =
                            Vec::with_capacity(t_fold + claims.len() + b_count * t);
                        pts_for_b.extend_from_slice(&xi_col_pts);

                        let mut claim_slots: Vec<usize> = Vec::new();
                        for (j, cl) in claims.iter().enumerate() {
                            if j == 0
                                && b_cur == 0
                                && let Some(pre) = precomputed_single_row_eval
                            {
                                claim_e_full[0][0..h].copy_from_slice(pre);
                            } else {
                                pts_for_b.push(&cl.point[log_h..]);
                                claim_slots.push(j);
                            }
                        }

                        // When `B > 1`, fill cross-block rows `b_cur != b_term` of commit OOD terms.
                        let mut ood_slots: Vec<usize> = Vec::new();
                        if b_count > 1 {
                            for (b_term, zetas_term) in all_zetas.iter().enumerate() {
                                if b_term == b_cur {
                                    continue;
                                }
                                for (l, zeta) in zetas_term.iter().enumerate() {
                                    let term_idx = b_term * t + l;
                                    pts_for_b.push(zeta);
                                    ood_slots.push(term_idx);
                                }
                            }
                        }

                        let res = evaluate_rows_at_points(witnesses[b_cur], h, &pts_for_b);
                        for tau in 0..t_fold {
                            stacked_xi_e[tau][b_cur * h..(b_cur + 1) * h]
                                .copy_from_slice(&res[tau * h..(tau + 1) * h]);
                        }
                        let mut cursor = t_fold;
                        for &claim_j in &claim_slots {
                            claim_e_full[claim_j][b_cur * h..(b_cur + 1) * h]
                                .copy_from_slice(&res[cursor * h..(cursor + 1) * h]);
                            cursor += 1;
                        }
                        for &term_idx in &ood_slots {
                            terms[term_idx].e_eval[b_cur * h..(b_cur + 1) * h]
                                .copy_from_slice(&res[cursor * h..(cursor + 1) * h]);
                            cursor += 1;
                        }
                    }

                    // Append claim terms to `terms` before measuring round 0 quadratic sumcheck!
                    for (j, cl) in claims.iter().enumerate() {
                        let b = cl.table_idx;
                        let eq_z1 = eq_table(&cl.point[..log_h]);
                        let mut u_row = F::zero_vec(h0);
                        for r_idx in 0..h {
                            u_row[b * h + r_idx] = alphas[j] * eq_z1[r_idx];
                        }
                        terms.push(CachedTerm {
                            u_row,
                            col_pt: cl.point[log_h..].to_vec(),
                            e_eval: core::mem::take(&mut claim_e_full[j]),
                        });
                    }
                    stacked_xi_e
                } else {
                    let mat = folded.as_ref().expect("folded witness present");
                    let res = evaluate_rows_at_points(mat, h_cur, &xi_col_pts);
                    (0..t_fold)
                        .map(|tau| res[tau * h_cur..(tau + 1) * h_cur].to_vec())
                        .collect()
                };

                // Compute quadratic sumcheck message `(g0, g2)` from cached `(u_row, e_eval)` in O(M * half_h)!
                let mut g0 = F::ZERO;
                let mut g2 = F::ZERO;
                for term in &terms {
                    let (u0, u1) = term.u_row.split_at(half_h);
                    let (e0, e1) = term.e_eval.split_at(half_h);
                    for i in 0..half_h {
                        g0 += u0[i] * e0[i];
                        g2 += (u0[i] + u1[i]) * (e0[i] + e1[i]);
                    }
                }
                let quad = [g0, g2];

                // Compute half-table OOD tags `b_{iota, tau} = <eq(xi_row), E_new[tau][iota]>`.
                let mut half_tags = Vec::with_capacity(t_fold);
                let mut xi_row_eqs = Vec::with_capacity(t_fold);
                for tau in 0..t_fold {
                    let eq_r = eq_table(xi_row_pts[tau]);
                    let (e0, e1) = new_e_evals[tau].split_at(half_h);
                    half_tags.push([dot(&eq_r, e0), dot(&eq_r, e1)]);
                    xi_row_eqs.push(eq_r);
                }

                transcript.absorb_fields(b"outer-fold-tags", half_tags.as_flattened());
                transcript.absorb_fields(b"outer-fold-quad", &quad);
                let r_fold = transcript.field(b"outer-fold-r");

                let g_r = g0 + r_fold * (s_cur + g2 + r_fold * g2);
                let sigmas = transcript.fields(b"outer-fold-sigma", 1 + t_fold);

                s_cur = sigmas[0] * g_r;
                for (tau, &[b0, b1]) in half_tags.iter().enumerate() {
                    s_cur += sigmas[1 + tau] * (b0 + r_fold * (b0 + b1));
                }

                // Fold every existing cached term's `u_row` (scaled by sigmas[0]) and `e_eval`.
                for term in &mut terms {
                    let mut next_u = F::zero_vec(half_h);
                    let mut next_e = F::zero_vec(half_h);
                    for i in 0..half_h {
                        let u_f = term.u_row[i] + r_fold * (term.u_row[i] + term.u_row[half_h + i]);
                        next_u[i] = sigmas[0] * u_f;
                        next_e[i] =
                            term.e_eval[i] + r_fold * (term.e_eval[i] + term.e_eval[half_h + i]);
                    }
                    term.u_row = next_u;
                    term.e_eval = next_e;
                }

                // Append the `t_fold` new terms with folded `e_eval`.
                for tau in 0..t_fold {
                    let mut u_new = xi_row_eqs[tau].clone();
                    let scale = sigmas[1 + tau];
                    for v in &mut u_new {
                        *v *= scale;
                    }
                    let mut e_new = F::zero_vec(half_h);
                    let src = &new_e_evals[tau];
                    for i in 0..half_h {
                        e_new[i] = src[i] + r_fold * (src[i] + src[half_h + i]);
                    }
                    terms.push(CachedTerm {
                        u_row: u_new,
                        col_pt: xi_col_pts[tau].to_vec(),
                        e_eval: e_new,
                    });
                }

                // Fold witness matrix `X^{(round)} -> X^{(round+1)}`.
                folded = Some(if round == 0 {
                    fold_stacked_rows_half(witnesses, h, r_fold)
                } else {
                    let prev = folded.take().unwrap();
                    fold_rows_half(&prev, h_cur, r_fold)
                });

                outer_folds.push(BeepFoldStep {
                    half_tags,
                    sumcheck: quad,
                });
            }
            folded.expect("v_star present")
        };
        let outer_row_folds_time = fold_start.elapsed();

        // Step 3: `hat_v = FFT(v^*)`, commit dynamic Stage-1 RS table, draw `t' = 2` OOD prelocks.
        let start = Instant::now();
        let mut spectrum = x_cur;
        debug_assert_eq!(spectrum.len(), cols);
        forward_transform(&mut spectrum, 1);
        let forward_fft_time = start.elapsed();

        let start = Instant::now();
        let dyn_table = self.backend.commit(&spectrum);
        let spectrum_root = dyn_table.root();
        let spectrum_commit_time = start.elapsed();
        transcript.absorb(b"spectrum-root", &spectrum_root);

        let start = Instant::now();
        let (xi_pts, inner_prelocks) = if u_in == 0 {
            (Vec::new(), Vec::new())
        } else {
            let dims = mu2 + nu;
            let flat = transcript.fields(b"inner-prelock-points", u_in * dims);
            let xi_pts: Vec<Vec<F>> = flat.chunks_exact(dims).map(<[F]>::to_vec).collect();
            let col_refs: Vec<&[F]> = xi_pts.iter().map(|p| &p[..mu2]).collect();
            let w_evals = eval_mle_points(&spectrum, &col_refs);
            let spec_evals: Vec<Vec<F>> = self
                .code
                .spectra()
                .chunks_exact(cols)
                .map(|chunk| eval_mle_points(chunk, &col_refs))
                .collect();
            let prelocks: Vec<F> = xi_pts
                .iter()
                .enumerate()
                .map(|(idx, pt)| {
                    let eq_blk = eq_table(&pt[mu2..]);
                    let mut val = eq_blk[0] * w_evals[idx];
                    for (b, evals) in spec_evals.iter().enumerate() {
                        val += eq_blk[b + 1] * evals[idx];
                    }
                    val
                })
                .collect();
            transcript.absorb_fields(b"inner-prelocks", &prelocks);
            (xi_pts, prelocks)
        };
        let inner_prelock_time = start.elapsed();

        // Step 4: ordered distinct without-replacement outer column queries `Q` and separate `tau`.
        let raw_q = transcript.columns_without_replacement(
            b"main-columns",
            params.num_queries(),
            params.encoded_cols(),
        );
        let (unique_q, _) = dedup_queries(&raw_q);
        let start = Instant::now();
        let columns = open_fn(&unique_q);
        let main_open_time = start.elapsed();
        let tau = transcript.field(b"selector-tau");

        // Step 5: build selectors `H_1..H_c`, fold `tau^q (F^{-1})^T w^*` into `H_1`, cubic sumcheck.
        let start = Instant::now();
        let (mut selectors, tau_q) = selector_tables(mu2, c, &raw_q, tau);
        let mut kernel_pts: Vec<&[F]> = Vec::with_capacity(terms.len());
        let mut kernel_weights: Vec<F> = Vec::with_capacity(terms.len());
        for term in &terms {
            debug_assert_eq!(term.u_row.len(), 1);
            let w = tau_q * term.u_row[0];
            if w != F::ZERO {
                kernel_pts.push(term.col_pt.as_slice());
                kernel_weights.push(w);
            }
        }
        add_scaled_inverse_kernels(&mut selectors[0], &kernel_pts, &kernel_weights);
        let selectors_time = start.elapsed();

        let start = Instant::now();
        let cubic = sumcheck::prove(&spectrum, selectors, self.code.spectra(), transcript);
        let sumcheck_time = start.elapsed();

        // Step 6: endpoints, `beta`, `sigma'_{0..t'}`, handoff to inner RS-BEEP prover.
        let start = Instant::now();
        transcript.absorb_fields(b"cubic-endpoint-values", &cubic.endpoints);
        let beta = transcript.field(b"inner-beta");
        let y_beta = eval_beta_linear(&cubic.endpoints, beta);
        let sigmas_prime = if u_in == 0 {
            vec![F::ONE]
        } else {
            transcript.fields(b"inner-lin-sigma-prime", 1 + u_in)
        };
        let v_lin = sigmas_prime[0] * y_beta + dot(&sigmas_prime[1..], &inner_prelocks);
        let inner = self.backend.prove(
            &dyn_table,
            &spectrum,
            self.code.spectra(),
            &cubic.point,
            beta,
            &xi_pts,
            &sigmas_prime,
            v_lin,
            transcript,
        );
        let inner_time = start.elapsed();

        (
            BatchCastorProof {
                outer_folds,
                spectrum_root,
                inner_prelocks,
                columns,
                sumcheck: cubic.messages,
                endpoints: cubic.endpoints,
                inner,
            },
            EvalTimings {
                outer_row_folds: outer_row_folds_time,
                forward_fft: forward_fft_time,
                spectrum_commit: spectrum_commit_time,
                inner_prelocks: inner_prelock_time,
                main_opening: main_open_time,
                selectors: selectors_time,
                sumcheck: sumcheck_time,
                inner_opening: inner_time,
            },
        )
    }
}
