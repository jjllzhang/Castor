//! Castor multilinear polynomial commitment scheme (Protocols 1–3, §5.2–§5.4).
//!
//! Aligns with the manuscript:
//! - Outer `h × k` systematic-plus-parity binary QA code over `Poly128` (`Algorithm 1` encoder)
//!   with commit-phase `t = 2` OOD row tags (`|cm| = 32 + 32*h` B).
//! - Protocol 1 (`eval`) and Protocol 3 (`batch_eval_independent`, `batch_eval_joint`):
//!   - Initial linear combination `W^{(0)}`,
//!   - `a = log(h * 2^ceil(log B))` virtual row folds (`t_fold = 4` default) using zero-allocation
//!     rank-1 cached row evaluations (never allocating an `O(N)` weight matrix `W^{(0)}`),
//!   - Single dynamic Stage-1 RS table commitment + `t' = 2` joint OOD pre-lock strictly before
//!     sampling outer without-replacement column queries `Q`,
//!   - Single `mu_2`-round cubic spectral sumcheck folding `tau^q (F^{-1})^T w^*` into `H_1`,
//!   - Handoff to Protocol 2 (`RsBeepBackend`) rate-reducing additive RS IOPP.
//! - Definition 2.12 `Open` verifier for single-table and single-tree joint commitments.

use std::time::Instant;

use rand::Rng;

use crate::alloc_util::AlignedBuf;
use crate::commit::{
    Code, ColumnVerifier, JointCommitment, JointCommitmentData, OpenAux, compute_param_id,
    sample_spectra,
};
use crate::field::BinaryField;
use crate::hash::{Blake3Hash, Digest, HashSpec};
use crate::merkle::{MainOpening, write_fields};
use crate::params::{ProximityBudget, without_replacement_error_bits};
use crate::poly::{
    dot, eq_index, eq_points, eq_table, eval_mle_points, evaluate_rows_at_points, fold_rows_half,
    fold_stacked_rows_half,
};
use crate::qa_encode::forward_transform;
use crate::rs_beep::{
    BeepFoldStep, RsBeepBackend, RsBeepBudget, RsBeepProof, RsBeepSchedule, RsBeepVerifier,
};
use crate::sumcheck::{self, CubicMessage};
use crate::tensor_kernel::{
    add_scaled_inverse_kernels, inverse_kernel, selector_tables, selector_values,
};
use crate::transcript::dedup_queries;
use crate::{
    CastorCommitment, CastorError, ChallengeField as F, CommitTimings, CommitmentData, EvalTimings,
    PcsParams, ProofSizeBreakdown, Transcript, VerifyTimings,
};

/// Opening proof produced by `CastorPcs::eval` (Protocol 1 + Protocol 2).
///
/// Strictly excludes `CastorCommitment` (`|pi|`, §7.2).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastorProof {
    pub outer_folds: Vec<BeepFoldStep>,
    pub spectrum_root: Digest,
    pub inner_prelocks: Vec<F>,
    pub columns: MainOpening<F>,
    pub sumcheck: Vec<CubicMessage>,
    pub endpoints: Vec<F>,
    pub inner: RsBeepProof,
}

impl CastorProof {
    pub fn size(&self) -> ProofSizeBreakdown {
        ProofSizeBreakdown {
            outer_row_folds: self.outer_folds.iter().map(BeepFoldStep::size_bytes).sum(),
            spectrum_root: size_of::<Digest>(),
            inner_prelocks: self.inner_prelocks.len() * F::NUM_BYTES,
            opened_main_columns: self.columns.values_bytes(),
            main_multiproof: self.columns.authentication_bytes(),
            cubic_sumcheck: self.sumcheck.len() * 3 * F::NUM_BYTES,
            endpoint_claims: self.endpoints.len() * F::NUM_BYTES,
            inner_opening: self.inner.size_bytes(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size().total_bytes());
        for step in &self.outer_folds {
            step.write_bytes(&mut out);
        }
        out.extend_from_slice(&self.spectrum_root);
        write_fields(&self.inner_prelocks, &mut out);
        self.columns.write_bytes(&mut out);
        for round in &self.sumcheck {
            write_fields(&round.fields(), &mut out);
        }
        write_fields(&self.endpoints, &mut out);
        self.inner.write_bytes(&mut out);
        out
    }
}

/// Evaluation claim `(table_idx, point, value)` for Protocol 3 (`BatchEval`, §5.4).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvalClaim<'a> {
    pub table_idx: usize,
    pub point: &'a [F],
    pub value: F,
}

/// Outer column openings for Protocol 3 (`BatchEval`), distinguishing independent commitments
/// (`B` separate Merkle multiproofs) from single-tree joint commitment (`1` shared multiproof).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BatchOuterOpenings {
    Independent(Vec<MainOpening<F>>),
    Joint(MainOpening<F>),
}

impl BatchOuterOpenings {
    pub fn values_bytes(&self) -> usize {
        match self {
            Self::Independent(v) => v.iter().map(MainOpening::values_bytes).sum(),
            Self::Joint(m) => m.values_bytes(),
        }
    }

    pub fn authentication_bytes(&self) -> usize {
        match self {
            Self::Independent(v) => v.iter().map(MainOpening::authentication_bytes).sum(),
            Self::Joint(m) => m.authentication_bytes(),
        }
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        match self {
            Self::Independent(v) => {
                for o in v {
                    o.write_bytes(out);
                }
            }
            Self::Joint(m) => m.write_bytes(out),
        }
    }
}

/// Batch evaluation proof produced by Protocol 3 (`BatchEval`) + single Protocol 2 opening (§5.4).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BatchCastorProof {
    pub outer_folds: Vec<BeepFoldStep>,
    pub spectrum_root: Digest,
    pub inner_prelocks: Vec<F>,
    pub columns: BatchOuterOpenings,
    pub sumcheck: Vec<CubicMessage>,
    pub endpoints: Vec<F>,
    pub inner: RsBeepProof,
}

impl BatchCastorProof {
    pub fn size(&self) -> ProofSizeBreakdown {
        ProofSizeBreakdown {
            outer_row_folds: self.outer_folds.iter().map(BeepFoldStep::size_bytes).sum(),
            spectrum_root: size_of::<Digest>(),
            inner_prelocks: self.inner_prelocks.len() * F::NUM_BYTES,
            opened_main_columns: self.columns.values_bytes(),
            main_multiproof: self.columns.authentication_bytes(),
            cubic_sumcheck: self.sumcheck.len() * 3 * F::NUM_BYTES,
            endpoint_claims: self.endpoints.len() * F::NUM_BYTES,
            inner_opening: self.inner.size_bytes(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size().total_bytes());
        for step in &self.outer_folds {
            step.write_bytes(&mut out);
        }
        out.extend_from_slice(&self.spectrum_root);
        write_fields(&self.inner_prelocks, &mut out);
        self.columns.write_bytes(&mut out);
        for round in &self.sumcheck {
            write_fields(&round.fields(), &mut out);
        }
        write_fields(&self.endpoints, &mut out);
        self.inner.write_bytes(&mut out);
        out
    }
}

/// Complete pure round-by-round (RBR) security breakdown for Castor (Theorem 5.2–5.4).
#[derive(Clone, Debug, PartialEq)]
pub struct CastorSecurityBudget {
    pub outer: ProximityBudget,
    pub inner: RsBeepBudget,
    pub setup_bits: f64,
    pub commit_ood_bits: f64,
    pub init_comb_bits: f64,
    pub outer_fold_bits: f64,
    pub inner_prelock_bits: f64,
    pub outer_sampling_bits: f64,
    pub tau_batch_bits: f64,
    pub cubic_round_bits: f64,
    pub beta_batch_bits: f64,
    pub sigma_prime_bits: f64,
    pub switch_rbr_bits: f64,
    pub rbr_bits: f64,
}

impl CastorSecurityBudget {
    pub fn compute(
        params: PcsParams,
        outer: ProximityBudget,
        inner_schedule: &RsBeepSchedule,
    ) -> Result<Self, CastorError> {
        if !outer.matches_geometry(params) {
            return Err(CastorError::InvalidParameters(
                "outer proximity budget geometry does not match PcsParams",
            ));
        }
        let inner = inner_schedule.budget(params.log_cols(), params.log_inv_rate())?;
        let n = params.encoded_cols();
        let c = params.inv_rate();
        let q = params.num_queries();
        let l_in = inner.stages[0].list_bound;

        let commit_ood_bits = outer.ood_bits;
        let init_comb_bits = outer.init_comb_bits;
        let outer_fold_bits = outer.fold_round_bits;
        let inner_prelock_bits = inner.stages[0].prelock_round_bits;
        let outer_sampling_bits = without_replacement_error_bits(n, outer.radius + 1, q);
        let tau_batch_bits = (128.0 - (q.max(1) as f64).log2()).max(0.0);
        let cubic_round_bits = 128.0 - 3.0_f64.log2();
        let beta_batch_bits = if c <= 1 {
            f64::INFINITY
        } else {
            (128.0 - ((c - 1) as f64).log2()).max(0.0)
        };
        let sigma_prime_bits = (128.0 - (l_in as f64).log2()).max(0.0);

        let switch_rbr_bits = init_comb_bits
            .min(outer_fold_bits)
            .min(inner_prelock_bits)
            .min(outer_sampling_bits)
            .min(tau_batch_bits)
            .min(cubic_round_bits)
            .min(beta_batch_bits)
            .min(sigma_prime_bits);

        let rbr_bits = switch_rbr_bits.min(inner.rbr_bits);

        Ok(Self {
            outer,
            inner,
            setup_bits: outer.distance_failure_bits,
            commit_ood_bits,
            init_comb_bits,
            outer_fold_bits,
            inner_prelock_bits,
            outer_sampling_bits,
            tau_batch_bits,
            cubic_round_bits,
            beta_batch_bits,
            sigma_prime_bits,
            switch_rbr_bits,
            rbr_bits,
        })
    }
}

/// Prover key for Castor PCS generic over 256-bit `HashSpec` (`Blake3Hash` default, `Sha256Hash` optional).
pub struct CastorPcs<H: HashSpec = Blake3Hash> {
    code: Code,
    backend: RsBeepBackend<H>,
}

/// Compact public verifier key for Castor PCS.
#[derive(Clone)]
pub struct CastorVerifier<H: HashSpec = Blake3Hash> {
    column: ColumnVerifier,
    inner: RsBeepVerifier,
    _hash: core::marker::PhantomData<H>,
}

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

    /// Pure online binary QA parity encoding without Merkle hashing (for Table 3 microbenchmarks).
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

    /// Verify `Open(pp, cm; f, aux)` (Definition 2.12, §5.3).
    pub fn open_verify(
        &self,
        commitment: &CastorCommitment,
        witness: &[F],
        aux: &OpenAux,
        radius: usize,
    ) -> Result<(), CastorError> {
        self.code.verify_open::<H>(commitment, witness, aux, radius)
    }

    /// Verify block `block_idx` of a single-tree joint commitment `Open` (§5.4).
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

    /// Protocol 1: single-table multilinear evaluation proof.
    pub fn eval(
        &self,
        data: &CommitmentData<H>,
        point: &[F],
        transcript: &mut Transcript<H>,
    ) -> Result<(F, CastorProof, EvalTimings), CastorError> {
        self.code.check_data(data)?;
        if point.len() != self.params().ell() {
            return Err(CastorError::InvalidInput("evaluation point has wrong length"));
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
        )?;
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

    /// Protocol 3 (independent commitments): batch evaluation of `p` claims across `B` commitments.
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

        self.prove_core(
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
        )
    }

    /// Protocol 3 (single-tree joint commitment): batch evaluation sharing ONE outer Merkle multiproof.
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
        self.prove_core(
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
        )
    }

    pub fn verify(
        &self,
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
        proof: &CastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        self.verifier().verify(commitment, point, y, proof, transcript)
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
    ) -> Result<(BatchCastorProof, EvalTimings), CastorError>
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

        // First-round binding (§5.3): param_id, mode, (B, p), ordered commitments + ell_{0,b}, claims.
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

        let mut terms: Vec<CachedTerm> = Vec::with_capacity(claims.len() + b_count * t + a * t_fold);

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
        let mut x_cur: Option<Vec<F>> = None;

        if a == 0 {
            // Single row (B == 1, h == 1): no row folds needed!
            for (j, cl) in claims.iter().enumerate() {
                let col_pt = &cl.point[log_h..];
                terms.push(CachedTerm {
                    u_row: vec![alphas[j]],
                    col_pt: col_pt.to_vec(),
                    e_eval: vec![cl.value],
                });
            }
            x_cur = Some(witnesses[0].to_vec());
        } else {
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
                            if j == 0 && b_cur == 0 && precomputed_single_row_eval.is_some() {
                                claim_e_full[0][0..h]
                                    .copy_from_slice(precomputed_single_row_eval.unwrap());
                            } else {
                                pts_for_b.push(&cl.point[log_h..]);
                                claim_slots.push(j);
                            }
                        }

                        // When `B > 1`, fill cross-block rows `b_cur != b_term` of commit OOD terms.
                        let mut ood_slots: Vec<usize> = Vec::new();
                        if b_count > 1 {
                            for b_term in 0..b_count {
                                if b_term == b_cur {
                                    continue;
                                }
                                for l in 0..t {
                                    let term_idx = b_term * t + l;
                                    pts_for_b.push(&all_zetas[b_term][l]);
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
                    let mat = x_cur.as_ref().expect("folded witness present");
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
                x_cur = Some(if round == 0 {
                    fold_stacked_rows_half(witnesses, h, r_fold)
                } else {
                    let prev = x_cur.take().unwrap();
                    fold_rows_half(&prev, h_cur, r_fold)
                });

                outer_folds.push(BeepFoldStep {
                    half_tags,
                    sumcheck: quad,
                });
            }
        }
        let outer_row_folds_time = fold_start.elapsed();

        // Step 3: `hat_v = FFT(v^*)`, commit dynamic Stage-1 RS table, draw `t' = 2` OOD prelocks.
        let start = Instant::now();
        let mut spectrum = x_cur.expect("v_star present");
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

        // Step 6: endpoints, `beta`, `sigma'_{0..t'}`, handoff to Protocol 2.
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
            spectrum,
            self.code.spectra(),
            &cubic.point,
            beta,
            &xi_pts,
            &sigmas_prime,
            v_lin,
            transcript,
        );
        let inner_time = start.elapsed();

        Ok((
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
        ))
    }
}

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

    /// Protocol 1 verifier: single-table multilinear evaluation.
    pub fn verify(
        &self,
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
        proof: &CastorProof,
        transcript: &mut Transcript<H>,
    ) -> Result<VerifyTimings, CastorError> {
        if point.len() != self.params().ell() {
            return Err(CastorError::InvalidInput("evaluation point has wrong length"));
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

    /// Protocol 3 verifier for independent commitments.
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

    /// Protocol 3 verifier for single-tree joint commitment.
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
            return Err(CastorError::InvalidInput("invalid joint commitment or claims"));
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
        for b in 0..b_count {
            let (zetas, ell_0) = match mode {
                ProofMode::Single | ProofMode::BatchIndependent => {
                    self.column.outer_ood::<H>(&indep_roots[b])
                }
                ProofMode::BatchJoint => self.column.joint_ood::<H>(b_count, &joint_root.unwrap(), b),
            };
            all_zetas.push(zetas);
            ell_0s.push(ell_0);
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

        // Step 5: cubic sumcheck reduction and endpoint identity eq. (5.7).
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

        // Step 6: handoff to Protocol 2 verifier.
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
enum ProofMode {
    Single,
    BatchIndependent,
    BatchJoint,
}

impl ProofMode {
    fn tag(self) -> &'static [u8] {
        match self {
            Self::Single => b"castor/v4/single",
            Self::BatchIndependent => b"castor/v4/batch-independent",
            Self::BatchJoint => b"castor/v4/batch-joint",
        }
    }
}

enum VerifyColumnsRef<'a> {
    Single(&'a MainOpening<F>),
    Independent(&'a [MainOpening<F>]),
    Joint(&'a MainOpening<F>),
}

#[allow(clippy::too_many_arguments)]
fn bind_header<H: HashSpec>(
    transcript: &mut Transcript<H>,
    param_id: &Digest,
    mode: ProofMode,
    b_count: usize,
    indep_roots: &[Digest],
    joint_root: Option<Digest>,
    row_tags: &[&[F]],
    ell_0s: &[Digest],
    claims: &[EvalClaim<'_>],
) {
    transcript.absorb(b"param-id", param_id);
    transcript.absorb(b"mode", mode.tag());
    transcript.absorb_u64(b"num-tables", b_count as u64);
    transcript.absorb_u64(b"num-claims", claims.len() as u64);
    if let Some(root) = joint_root {
        transcript.absorb(b"joint-root", &root);
    }
    for b in 0..b_count {
        if joint_root.is_none() {
            transcript.absorb(b"table-root", &indep_roots[b]);
        }
        transcript.absorb(b"table-ell0", &ell_0s[b]);
        transcript.absorb_fields(b"table-row-tags", row_tags[b]);
    }
    for cl in claims {
        transcript.absorb_u64(b"claim-table", cl.table_idx as u64);
        transcript.absorb_fields(b"claim-point", cl.point);
        transcript.absorb_fields(b"claim-value", &[cl.value]);
    }
}

fn eval_beta_linear(endpoints: &[F], beta: F) -> F {
    let mut acc = endpoints[0];
    let mut pow = beta;
    for &ep in &endpoints[1..] {
        acc += pow * ep;
        pow *= beta;
    }
    acc
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::hash::{Blake3Hash, Sha256Hash};
    use crate::params::JohnsonRadiusMode;
    use crate::rs_beep::InnerSchedulePreset;

    fn make_pcs<H: HashSpec>(
        ell: usize,
        log_rows: usize,
        inv_rate: usize,
        preset: InnerSchedulePreset,
        seed: u64,
    ) -> (CastorPcs<H>, ProximityBudget) {
        let log_cols = ell - log_rows;
        let outer = ProximityBudget::derive(
            log_rows,
            log_cols,
            inv_rate,
            JohnsonRadiusMode::Endpoint,
            100,
            None,
        )
        .unwrap();
        let params = outer.to_pcs_params(0).unwrap();
        let sched = RsBeepSchedule::from_preset(
            preset,
            ell,
            log_cols,
            inv_rate.ilog2() as usize,
            100,
            0,
        )
        .unwrap();
        let budget = CastorSecurityBudget::compute(params, outer, &sched).unwrap();
        assert!(budget.rbr_bits >= 100.0, "rbr={}", budget.rbr_bits);
        let pcs = CastorPcs::<H>::setup(params, sched, &mut StdRng::seed_from_u64(seed)).unwrap();
        (pcs, outer)
    }

    fn direct_mle(table: &[F], pt: &[F]) -> F {
        table
            .iter()
            .enumerate()
            .map(|(idx, &val)| val * eq_index(pt, idx))
            .sum()
    }

    #[test]
    fn protocol1_roundtrip_open_and_sizes_blake3_and_sha256() {
        for (ell, log_rows, inv_rate, preset) in [
            (10, 3, 2, InnerSchedulePreset::Balanced),
            (11, 3, 4, InnerSchedulePreset::Fast),
            (12, 4, 2, InnerSchedulePreset::Thm53),
            (8, 0, 2, InnerSchedulePreset::Balanced), // edge case log_rows == 0 (a == 0)
        ] {
            let (pcs_b3, outer) = make_pcs::<Blake3Hash>(ell, log_rows, inv_rate, preset, 1001);
            let mut rng = StdRng::seed_from_u64(2002 + ell as u64);
            let witness: Vec<F> = (0..1 << ell).map(|_| F::random(&mut rng)).collect();
            let point: Vec<F> = (0..ell).map(|_| F::random(&mut rng)).collect();
            let expected_y = direct_mle(&witness, &point);

            let (cm, data, _) = pcs_b3.commit_with_timings(witness.clone()).unwrap();
            assert_eq!(cm.size_bytes(), 32 + 32 * (1 << log_rows));
            assert_eq!(cm.to_bytes().len(), cm.size_bytes());

            // Full Open & partial Open (exact n - e columns)
            let full_aux = data.open_full_aux();
            pcs_b3
                .open_verify(&cm, &witness, &full_aux, outer.radius())
                .unwrap();
            let min_agree = pcs_b3.params().encoded_cols() - outer.radius();
            let partial_indices: Vec<usize> = (0..min_agree).collect();
            let partial_aux = data.open_partial_aux(&partial_indices);
            pcs_b3
                .open_verify(&cm, &witness, &partial_aux, outer.radius())
                .unwrap();
            // One column fewer than n - e must fail Open
            if min_agree > 1 {
                let short_aux = data.open_partial_aux(&partial_indices[..min_agree - 1]);
                assert!(
                    pcs_b3
                        .open_verify(&cm, &witness, &short_aux, outer.radius())
                        .is_err()
                );
            }

            let mut pt = Transcript::<Blake3Hash>::new(b"p1/test");
            let (y, proof, _) = pcs_b3.eval(&data, &point, &mut pt).unwrap();
            assert_eq!(y, expected_y);
            assert_eq!(proof.to_bytes().len(), proof.size().total_bytes());

            let mut vt = Transcript::<Blake3Hash>::new(b"p1/test");
            pcs_b3.verify(&cm, &point, y, &proof, &mut vt).unwrap();

            let mut vt_bad = Transcript::<Blake3Hash>::new(b"p1/test");
            assert!(pcs_b3.verify(&cm, &point, y + F::ONE, &proof, &mut vt_bad).is_err());

            // Also verify SHA-256 instantiation!
            let (pcs_sha, _) = make_pcs::<Sha256Hash>(ell, log_rows, inv_rate, preset, 3003);
            let (cm_s, data_s) = pcs_sha.commit(witness).unwrap();
            let mut pt_s = Transcript::<Sha256Hash>::new(b"p1/sha");
            let (y_s, proof_s, _) = pcs_sha.eval(&data_s, &point, &mut pt_s).unwrap();
            assert_eq!(y_s, expected_y);
            let mut vt_s = Transcript::<Sha256Hash>::new(b"p1/sha");
            pcs_sha.verify(&cm_s, &point, y_s, &proof_s, &mut vt_s).unwrap();
        }
    }

    #[test]
    fn protocol3_batch_eval_independent_and_joint_roundtrip() {
        let ell = 10;
        let log_rows = 3;
        let (pcs, outer) = make_pcs::<Blake3Hash>(ell, log_rows, 2, InnerSchedulePreset::Balanced, 777);
        let mut rng = StdRng::seed_from_u64(888);

        // Non-power-of-two B = 3 tables (tests zero-padding to H_0 = 4 * h!) and p = 5 claims.
        let witnesses: Vec<Vec<F>> = (0..3)
            .map(|_| (0..1 << ell).map(|_| F::random(&mut rng)).collect())
            .collect();
        let points: Vec<Vec<F>> = (0..5)
            .map(|_| (0..ell).map(|_| F::random(&mut rng)).collect())
            .collect();
        let table_idxs = [0usize, 1, 2, 0, 2];
        let claims: Vec<EvalClaim<'_>> = (0..5)
            .map(|j| {
                let b = table_idxs[j];
                EvalClaim {
                    table_idx: b,
                    point: &points[j],
                    value: direct_mle(&witnesses[b], &points[j]),
                }
            })
            .collect();

        // 1) Independent commitments mode
        let mut cms = Vec::new();
        let mut datas = Vec::new();
        for w in &witnesses {
            let (cm, d) = pcs.commit(w.clone()).unwrap();
            cms.push(cm);
            datas.push(d);
        }
        let data_refs: Vec<&CommitmentData<Blake3Hash>> = datas.iter().collect();
        let cm_refs: Vec<&CastorCommitment> = cms.iter().collect();

        let mut pt = Transcript::<Blake3Hash>::new(b"p3/indep");
        let (proof_indep, _) = pcs
            .batch_eval_independent(&data_refs, &claims, &mut pt)
            .unwrap();
        assert_eq!(proof_indep.to_bytes().len(), proof_indep.size().total_bytes());

        let mut vt = Transcript::<Blake3Hash>::new(b"p3/indep");
        pcs.verify_batch_independent(&cm_refs, &claims, &proof_indep, &mut vt)
            .unwrap();

        // 2) Single-tree joint commitment mode
        let (jcm, jdata) = pcs.commit_joint(witnesses.clone()).unwrap();
        assert_eq!(jcm.to_bytes().len(), jcm.size_bytes());
        let jaux = jdata.open_full_aux();
        for b in 0..3 {
            pcs.open_verify_joint(&jcm, b, &witnesses[b], &jaux, outer.radius())
                .unwrap();
        }

        let mut pt_j = Transcript::<Blake3Hash>::new(b"p3/joint");
        let (proof_joint, _) = pcs.batch_eval_joint(&jdata, &claims, &mut pt_j).unwrap();
        assert_eq!(proof_joint.to_bytes().len(), proof_joint.size().total_bytes());
        // Single-tree joint mode must have strictly smaller outer Merkle multiproof than independent!
        assert!(
            proof_joint.size().main_multiproof < proof_indep.size().main_multiproof,
            "joint auth={} indep auth={}",
            proof_joint.size().main_multiproof,
            proof_indep.size().main_multiproof
        );

        let mut vt_j = Transcript::<Blake3Hash>::new(b"p3/joint");
        pcs.verify_batch_joint(&jcm, &claims, &proof_joint, &mut vt_j)
            .unwrap();

        // Tampering any claim value must reject!
        let mut bad_claims = claims.clone();
        bad_claims[3].value += F::ONE;
        let mut vt_bad = Transcript::<Blake3Hash>::new(b"p3/joint");
        assert!(
            pcs.verify_batch_joint(&jcm, &bad_claims, &proof_joint, &mut vt_bad)
                .is_err()
        );
    }
}
