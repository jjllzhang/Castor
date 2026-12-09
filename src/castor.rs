//! Castor multilinear polynomial commitment scheme.
//!
//! Combines a flat systematic-plus-parity outer binary QA commitment with a multi-stage
//! interleaved additive Reed–Solomon inner opening:
//! - Outer `m × k` systematic-plus-parity binary QA code over `F_{2^128}` multipliers
//!   with commit-phase row evaluation tags `B_0`.
//! - Single dynamic inner codeword re-encoding (`w = E v`) and joint inner pre-locking
//!   strictly before sampling outer columns `Q`.
//! - Single `mu2`-round cubic spectral sumcheck folding `H_1`, `tau^s D̃(z_2, ·)`, and all
//!   `u` outer row-tag inverse kernels `tau^{s+l} D̃(zeta_l, ·)` into `selectors[0]`.
//! - Linear inner product reduction finished by multi-stage rate-1/8 interleaved additive
//!   RS + BEEP list folding.

use std::time::Instant;

use rand::Rng;

use crate::commit::{Code, ColumnVerifier, sample_spectra};
use crate::field::{BinaryField, EmbedInto};
use crate::merkle::{MainOpening, write_fields};
use crate::params::{
    ProximityBudget, beep_tag_round_bits, without_replacement_error_bits,
};
use crate::poly::{dot, eq_table, eval_mle_points, evaluate_rows_at_point, fold_row};
use crate::qa_encode::forward_transform;
use crate::rs_beep::{RsBeepBackend, RsBeepBudget, RsBeepConfig, RsBeepProof, RsBeepVerifier};
use crate::sumcheck::{self, CubicMessage};
use crate::tensor_kernel::{
    add_scaled_inverse_kernels, inverse_kernel, selector_tables, selector_values,
};
use crate::{
    CastorCommitment, CastorError, ChallengeField as F, CommitTimings, CommitmentData, Digest,
    EvalTimings, PcsParams, ProofSizeBreakdown, Transcript, VerifyTimings,
};

/// Opening proof produced by `CastorPcs::eval`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastorProof<W = F> {
    pub row_evaluations: Vec<F>,
    pub spectrum_root: Digest,
    pub inner_prelocks: Vec<F>,
    pub columns: MainOpening<W, F>,
    pub sumcheck: Vec<CubicMessage>,
    pub endpoints: Vec<F>,
    pub inner: RsBeepProof,
}

impl<W: BinaryField> CastorProof<W> {
    pub fn size(&self) -> ProofSizeBreakdown {
        ProofSizeBreakdown {
            row_evaluations: self.row_evaluations.len() * F::NUM_BYTES,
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
        write_fields(&self.row_evaluations, &mut out);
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

/// Pure round-by-round (RBR) security breakdown across the outer reduction and inner RS-BEEP stages.
#[derive(Clone, Debug, PartialEq)]
pub struct CastorSecurityBudget {
    pub outer: ProximityBudget,
    pub inner: RsBeepBudget,
    pub setup_bits: f64,
    pub outer_tag_bits: f64,
    pub projection_bits: f64,
    pub inner_prelock_bits: f64,
    pub outer_sampling_bits: f64,
    pub tau_batch_bits: f64,
    pub cubic_round_bits: f64,
    pub beta_batch_bits: f64,
    pub gamma_agg_bits: f64,
    pub switch_rbr_bits: f64,
    pub rbr_bits: f64,
    pub rbr_cons_bits: f64,
}

impl CastorSecurityBudget {
    pub fn compute(
        params: PcsParams,
        outer: ProximityBudget,
        inner_cfg: RsBeepConfig,
    ) -> Result<Self, CastorError> {
        if !outer.matches_geometry(params) {
            return Err(CastorError::InvalidParameters(
                "outer proximity budget geometry does not match PcsParams",
            ));
        }
        let inner = inner_cfg.budget(params.log_cols(), params.log_inv_rate())?;
        let n = params.encoded_cols();
        let m = params.rows();
        let mu2 = params.log_cols();
        let c = params.inv_rate();
        let s = params.num_queries();
        let u = params.num_outer_tags();
        let u_in = inner_cfg.prelock_points;
        let l_in = inner.stages[0].list_bound;

        let outer_tag_bits =
            beep_tag_round_bits(n, outer.abs_distance, outer.radius, m, mu2, u, outer.theta)?;
        let projection_bits = outer.projection_round_bits;
        let inner_prelock_bits = inner.stages[0].prelock_round_bits;
        let outer_sampling_bits = without_replacement_error_bits(n, outer.radius + 1, s);
        let tau_batch_bits = (128.0 - ((s + u).max(1) as f64).log2()).max(0.0);
        let cubic_round_bits = 128.0 - 3.0_f64.log2();
        let beta_batch_bits = if c <= 1 {
            f64::INFINITY
        } else {
            (128.0 - ((c - 1) as f64).log2()).max(0.0)
        };
        let gamma_agg_bits = if u_in == 0 {
            f64::INFINITY
        } else {
            (128.0 - (l_in as f64).log2()).max(0.0)
        };

        let switch_rbr_bits = outer_tag_bits
            .min(projection_bits)
            .min(inner_prelock_bits)
            .min(outer_sampling_bits)
            .min(tau_batch_bits)
            .min(cubic_round_bits)
            .min(beta_batch_bits)
            .min(gamma_agg_bits);

        let rbr_bits = switch_rbr_bits.min(inner.rbr_bits);
        let rbr_cons_bits = switch_rbr_bits.min(inner.rbr_cons_bits);

        Ok(Self {
            outer,
            inner,
            setup_bits: outer.distance_failure_bits,
            outer_tag_bits,
            projection_bits,
            inner_prelock_bits,
            outer_sampling_bits,
            tau_batch_bits,
            cubic_round_bits,
            beta_batch_bits,
            gamma_agg_bits,
            switch_rbr_bits,
            rbr_bits,
            rbr_cons_bits,
        })
    }
}

/// Prover key for Castor PCS.
///
/// Boolean evaluation tables use little-endian (LSB-first) variable indexing: entry `witness[i]`
/// corresponds to boolean assignment `b_k = (i >> k) & 1` for variable `k in 0..ell`. The first
/// `log_rows` variables (`point[0..log_rows]`) index rows contiguously within each column, and
/// the remaining `log_cols` variables (`point[log_rows..ell]`) index columns.
pub struct CastorPcs {
    code: Code,
    backend: RsBeepBackend,
}

/// Compact public verifier key for Castor PCS.
#[derive(Clone, Copy)]
pub struct CastorVerifier {
    column: ColumnVerifier,
    inner: RsBeepVerifier,
}

impl CastorPcs {
    pub fn setup(
        params: PcsParams,
        inner: RsBeepConfig,
        rng: &mut impl Rng,
    ) -> Result<Self, CastorError> {
        Self::from_spectra(params, inner, sample_spectra(params, rng))
    }

    pub fn from_spectra(
        params: PcsParams,
        inner: RsBeepConfig,
        spectra: Vec<F>,
    ) -> Result<Self, CastorError> {
        let backend = RsBeepBackend::setup(inner, params.log_cols(), params.log_inv_rate(), &spectra)?;
        let code = Code::new(params, spectra)?;
        Ok(Self { code, backend })
    }

    pub fn params(&self) -> PcsParams {
        self.code.verifier.params
    }

    pub fn inner_config(&self) -> RsBeepConfig {
        self.backend.verifier.config
    }

    pub fn parameter_root(&self) -> Digest {
        self.backend.verifier.param_root
    }

    pub fn verifier(&self) -> CastorVerifier {
        CastorVerifier {
            column: self.code.verifier,
            inner: self.backend.verifier,
        }
    }

    pub fn commit<W: EmbedInto<F>>(
        &self,
        witness: Vec<W>,
    ) -> Result<(CastorCommitment, CommitmentData<W>), CastorError> {
        self.code.commit(witness)
    }

    pub fn commit_with_timings<W: EmbedInto<F>>(
        &self,
        witness: Vec<W>,
    ) -> Result<(CastorCommitment, CommitmentData<W>, CommitTimings), CastorError> {
        self.code.commit_with_timings(witness)
    }

    pub fn commit_full(
        &self,
        witness: Vec<F>,
    ) -> Result<(CastorCommitment, CommitmentData<F>), CastorError> {
        self.code.commit_full(witness)
    }

    pub fn eval<W: EmbedInto<F>>(
        &self,
        data: &CommitmentData<W>,
        point: &[F],
        transcript: &mut Transcript,
    ) -> Result<(F, CastorProof<W>, EvalTimings), CastorError> {
        self.code.check_input(data, point)?;
        let params = self.code.verifier.params;
        let rows = params.rows();
        let cols = params.cols();
        let mu2 = params.log_cols();
        let nu = params.log_inv_rate();
        let c = params.inv_rate();
        let u = params.num_outer_tags();
        let u_in = self.backend.verifier.config.prelock_points;
        let (row_point, col_point) = point.split_at(params.log_rows());

        // Step 1: evaluate rows at z_2 and derive row-combination weights rho.
        let start = Instant::now();
        let row_evaluations = evaluate_rows_at_point(&data.witness, rows, col_point);
        let y = dot(&eq_table(row_point), &row_evaluations);
        let row_eval_time = start.elapsed();

        let commitment = data.commitment();
        let zetas = self.code.verifier.outer_tag_points::<W>(&commitment.root);
        self.code
            .verifier
            .begin::<W>(transcript, b"castor/v3", &commitment, point, y);
        self.backend.verifier.bind_parameters(transcript);
        transcript.absorb_fields(b"row-evaluations", &row_evaluations);
        let rho = transcript.fields(b"row-combination", rows);

        // Step 2: fold witness rows -> v, compute outer spectrum w = E v, commit single dynamic RS table.
        let start = Instant::now();
        let mut spectrum = fold_row(&data.witness, &rho);
        forward_transform(&mut spectrum, 1);
        let row_comb_time = start.elapsed();

        let start = Instant::now();
        let dyn_table = self.backend.commit(&spectrum);
        let spectrum_root = dyn_table.root();
        let spectrum_commit_time = start.elapsed();
        transcript.absorb(b"spectrum-root", &spectrum_root);

        // Step 2 (continued): joint inner pre-locking STRICTLY before outer column sampling Q.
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
                .map(|(t, pt)| {
                    let eq_blk = eq_table(&pt[mu2..]);
                    let mut val = eq_blk[0] * w_evals[t];
                    for (b, evals) in spec_evals.iter().enumerate() {
                        val += eq_blk[b + 1] * evals[t];
                    }
                    val
                })
                .collect();
            transcript.absorb_fields(b"inner-prelocks", &prelocks);
            (xi_pts, prelocks)
        };
        let inner_prelock_time = start.elapsed();

        // Step 3: delayed without-replacement outer column queries Q.
        let indices = transcript.sorted_columns(
            b"main-columns",
            params.num_queries(),
            params.encoded_cols(),
        );
        let start = Instant::now();
        let columns = data.open_columns(&indices);
        let main_open_time = start.elapsed();
        transcript.absorb_main_columns(&columns);
        let tau = transcript.field(b"selector-tau");

        // Step 4: build dual selectors H_1..H_c, fold tau^s D̃(z_2, ·) and u outer tags into H_1, run cubic sumcheck.
        let start = Instant::now();
        let (mut selectors, tau_s) = selector_tables(mu2, c, &indices, tau);
        let mut kernel_pts: Vec<&[F]> = Vec::with_capacity(1 + u);
        let mut kernel_weights: Vec<F> = Vec::with_capacity(1 + u);
        kernel_pts.push(col_point);
        kernel_weights.push(tau_s);
        let mut power = tau_s;
        for zeta in &zetas {
            power *= tau;
            kernel_pts.push(zeta.as_slice());
            kernel_weights.push(power);
        }
        add_scaled_inverse_kernels(&mut selectors[0], &kernel_pts, &kernel_weights);
        let selectors_time = start.elapsed();

        let start = Instant::now();
        let cubic = sumcheck::prove(&spectrum, selectors, self.code.spectra(), transcript);
        let sumcheck_time = start.elapsed();

        // Step 5: export constrained linear inner product instance into the RS-BEEP backend.
        let start = Instant::now();
        transcript.absorb_fields(b"cubic-endpoint-values", &cubic.endpoints);
        let beta = transcript.field(b"inner-beta");
        let y_beta = eval_beta_linear(&cubic.endpoints, beta);
        let gammas = if u_in == 0 {
            vec![F::ONE]
        } else {
            transcript.fields(b"inner-lin-gammas", 1 + u_in)
        };
        let mu_lin = gammas[0] * y_beta + dot(&gammas[1..], &inner_prelocks);
        let inner = self.backend.prove(
            &dyn_table,
            spectrum,
            self.code.spectra(),
            &cubic.point,
            beta,
            &xi_pts,
            &gammas,
            mu_lin,
            transcript,
        );
        let inner_time = start.elapsed();

        Ok((
            y,
            CastorProof {
                row_evaluations,
                spectrum_root,
                inner_prelocks,
                columns,
                sumcheck: cubic.messages,
                endpoints: cubic.endpoints,
                inner,
            },
            EvalTimings {
                row_evaluations: row_eval_time,
                row_combinations: row_comb_time,
                spectrum_commit: spectrum_commit_time,
                inner_prelocks: inner_prelock_time,
                main_opening: main_open_time,
                selectors: selectors_time,
                sumcheck: sumcheck_time,
                inner_opening: inner_time,
            },
        ))
    }

    pub fn verify<W: BinaryField + EmbedInto<F>>(
        &self,
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
        proof: &CastorProof<W>,
        transcript: &mut Transcript,
    ) -> Result<VerifyTimings, CastorError> {
        self.verifier()
            .verify(commitment, point, y, proof, transcript)
    }
}

impl CastorVerifier {
    pub fn params(&self) -> PcsParams {
        self.column.params
    }

    pub fn inner_config(&self) -> RsBeepConfig {
        self.inner.config
    }

    pub fn parameter_root(&self) -> Digest {
        self.inner.param_root
    }

    pub fn verify<W: BinaryField + EmbedInto<F>>(
        &self,
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
        proof: &CastorProof<W>,
        transcript: &mut Transcript,
    ) -> Result<VerifyTimings, CastorError> {
        use CastorError::{InvalidInput, InvalidProof};
        let params = self.column.params;
        let rows = params.rows();
        let mu2 = params.log_cols();
        let nu = params.log_inv_rate();
        let c = params.inv_rate();
        let u = params.num_outer_tags();
        let u_in = self.inner.config.prelock_points;

        if point.len() != params.ell() {
            return Err(InvalidInput("evaluation point has the wrong length"));
        }
        if commitment.row_tags.len() != u * rows {
            return Err(InvalidProof("outer commitment row tags length"));
        }
        if proof.row_evaluations.len() != rows
            || proof.inner_prelocks.len() != u_in
            || proof.sumcheck.len() != mu2
            || proof.endpoints.len() != c
        {
            return Err(InvalidProof("castor proof shape"));
        }

        let (row_point, col_point) = point.split_at(params.log_rows());
        if dot(&eq_table(row_point), &proof.row_evaluations) != y {
            return Err(InvalidProof("row evaluations do not match claimed value"));
        }

        let zetas = self.column.outer_tag_points::<W>(&commitment.root);
        self.column
            .begin::<W>(transcript, b"castor/v3", commitment, point, y);
        self.inner.bind_parameters(transcript);
        transcript.absorb_fields(b"row-evaluations", &proof.row_evaluations);
        let rho = transcript.fields(b"row-combination", rows);
        transcript.absorb(b"spectrum-root", &proof.spectrum_root);

        let xi_pts = if u_in == 0 {
            Vec::new()
        } else {
            let dims = mu2 + nu;
            let flat = transcript.fields(b"inner-prelock-points", u_in * dims);
            transcript.absorb_fields(b"inner-prelocks", &proof.inner_prelocks);
            flat.chunks_exact(dims).map(<[F]>::to_vec).collect()
        };

        let indices = transcript.sorted_columns(
            b"main-columns",
            params.num_queries(),
            params.encoded_cols(),
        );
        let start = Instant::now();
        self.column
            .verify_columns::<W>(&commitment.root, &indices, &proof.columns)?;
        let main_auth_time = start.elapsed();
        transcript.absorb_main_columns(&proof.columns);
        let tau = transcript.field(b"selector-tau");

        let initial = column_claim(
            &rho,
            &proof.columns,
            &proof.row_evaluations,
            &commitment.row_tags,
            tau,
            rows,
        );
        let (final_sum, r) = sumcheck::reduce(&proof.sumcheck, initial, transcript);

        let start = Instant::now();
        let (selectors, tau_s) = selector_values(&r, c, &indices, tau);
        let mut extra = tau_s * inverse_kernel(col_point, &r);
        let mut power = tau_s;
        for zeta in &zetas {
            power *= tau;
            extra += power * inverse_kernel(zeta, &r);
        }
        let selector_time = start.elapsed();

        let combined = selectors[0] + dot(&selectors[1..], &proof.endpoints[1..]) + extra;
        if final_sum != proof.endpoints[0] * combined {
            return Err(InvalidProof("cubic sumcheck evaluation"));
        }

        let start = Instant::now();
        transcript.absorb_fields(b"cubic-endpoint-values", &proof.endpoints);
        let beta = transcript.field(b"inner-beta");
        let y_beta = eval_beta_linear(&proof.endpoints, beta);
        let gammas = if u_in == 0 {
            vec![F::ONE]
        } else {
            transcript.fields(b"inner-lin-gammas", 1 + u_in)
        };
        let mu_lin = gammas[0] * y_beta + dot(&gammas[1..], &proof.inner_prelocks);
        self.inner.verify(
            &proof.spectrum_root,
            &r,
            beta,
            &xi_pts,
            &gammas,
            mu_lin,
            &proof.inner,
            transcript,
        )?;
        let inner_time = start.elapsed();

        Ok(VerifyTimings {
            main_authentication: main_auth_time,
            selector_lookup: selector_time,
            inner_verification: inner_time,
        })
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

fn column_claim<W: EmbedInto<F>>(
    rho: &[F],
    columns: &MainOpening<W, F>,
    row_evaluations: &[F],
    row_tags: &[F],
    tau: F,
    rows: usize,
) -> F {
    let mut sum = F::ZERO;
    let mut power = F::ONE;
    for col in columns.systematic.chunks_exact(rows) {
        sum += power * dot(rho, col);
        power *= tau;
    }
    for col in columns.parity.chunks_exact(rows) {
        sum += power * dot(rho, col);
        power *= tau;
    }
    sum += power * dot(rho, row_evaluations);
    for tag_col in row_tags.chunks_exact(rows) {
        power *= tau;
        sum += power * dot(rho, tag_col);
    }
    sum
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::{F4Poly16, F4Poly32, F4Poly64, JohnsonRadiusMode};

    fn roundtrip<W: EmbedInto<F>>(params: PcsParams, inner: RsBeepConfig, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let witness: Vec<W> = (0..params.num_values())
            .map(|_| W::random(&mut rng))
            .collect();
        let point1: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
        let point2: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
        let pcs = CastorPcs::setup(params, inner, &mut StdRng::seed_from_u64(seed ^ 1)).unwrap();

        let (commitment, data, commit_timings) = pcs.commit_with_timings(witness).unwrap();
        assert_eq!(commitment.to_bytes().len(), commitment.size_bytes());
        assert!(commit_timings.encode_and_merkle.as_nanos() > 0);

        for (idx, point) in [&point1, &point2].into_iter().enumerate() {
            let label = format!("castor/unit-{seed}-{idx}");
            let mut pt = Transcript::new(label.as_bytes());
            let (y, proof, _) = pcs.eval(&data, point, &mut pt).unwrap();
            assert_eq!(proof.to_bytes().len(), proof.size().total_bytes());

            let mut vt = Transcript::new(label.as_bytes());
            pcs.verify(&commitment, point, y, &proof, &mut vt).unwrap();

            let mut vt_bad = Transcript::new(label.as_bytes());
            assert!(
                pcs.verify(&commitment, point, y + F::ONE, &proof, &mut vt_bad)
                    .is_err()
            );
        }
    }

    #[test]
    fn composite_rbr_budgets_at_m24() {
        for (rate, delta, exp_rbr, exp_cons) in [
            (2usize, 0.40, 100.24, 100.24),
            (4usize, 0.70, 100.51, 100.51),
        ] {
            let outer = ProximityBudget::derive(
                5,
                19,
                rate,
                JohnsonRadiusMode::Endpoint,
                100,
                Some(delta),
            )
            .unwrap();
            let params = PcsParams::new(
                24,
                5,
                rate.ilog2() as usize,
                outer.queries(),
                outer.outer_tags(),
                0,
            )
            .unwrap();
            let budget =
                CastorSecurityBudget::compute(params, outer, RsBeepConfig::default()).unwrap();
            assert!(budget.setup_bits > 130.98);
            assert!(
                (budget.rbr_bits - exp_rbr).abs() < 0.01,
                "rate={rate} rbr={} expected={exp_rbr}",
                budget.rbr_bits
            );
            assert!(
                (budget.rbr_cons_bits - exp_cons).abs() < 0.01,
                "rate={rate} cons={} expected={exp_cons}",
                budget.rbr_cons_bits
            );
        }
    }

    #[test]
    fn budget_rejects_mismatched_outer_geometry() {
        // Same encoded length n = 2^21, but (k = 2^19, c = 4) vs (k = 2^20, c = 2).
        let outer =
            ProximityBudget::derive(5, 19, 4, JohnsonRadiusMode::Endpoint, 100, Some(0.70))
                .unwrap();
        let wrong_rate = PcsParams::new(25, 5, 1, outer.queries(), outer.outer_tags(), 0).unwrap();
        assert!(matches!(
            CastorSecurityBudget::compute(wrong_rate, outer, RsBeepConfig::default()),
            Err(CastorError::InvalidParameters(_))
        ));

        let wrong_rows = PcsParams::new(23, 4, 2, outer.queries(), outer.outer_tags(), 0).unwrap();
        assert!(matches!(
            CastorSecurityBudget::compute(wrong_rows, outer, RsBeepConfig::default()),
            Err(CastorError::InvalidParameters(_))
        ));
    }

    #[test]
    fn singleton_list_budget_counts_seed_and_gamma_rounds() {
        // Outer L_out = 1 (n=16, d=4, e=0) with u=0 must report 0 tag-round bits, not infinity.
        let outer =
            ProximityBudget::derive(1, 3, 2, JohnsonRadiusMode::Explicit(0), 100, Some(0.25))
                .unwrap();
        assert_eq!(outer.list_bound(), 1);
        let params_zero_tags = PcsParams::new(4, 1, 1, outer.queries(), 0, 0).unwrap();
        let inner_list = RsBeepConfig {
            log_blowup: 2,
            log_interleave: 1,
            max_final_log_size: 2,
            prelock_points: 1,
            step_tags: 2,
            queries: 4,
            cap_log: 0,
        };
        let b_zero = CastorSecurityBudget::compute(params_zero_tags, outer, inner_list).unwrap();
        assert_eq!(b_zero.outer_tag_bits, 0.0);
        assert_eq!(b_zero.rbr_bits, 0.0);

        // Inner L_in = 1 (log_cols=2, log_blowup=1 -> n=4, d_true=3, e=1, L=1):
        // u_in > 0 still draws gammas (1/|F| = 128b), while u_in = 0 skips the round (infinity).
        let outer_small =
            ProximityBudget::derive(1, 2, 2, JohnsonRadiusMode::Explicit(0), 100, Some(0.125))
                .unwrap();
        let params_small =
            PcsParams::new(3, 1, 1, outer_small.queries(), outer_small.outer_tags(), 0).unwrap();
        let inner_with_prelock = RsBeepConfig {
            log_blowup: 1,
            log_interleave: 1,
            max_final_log_size: 1,
            prelock_points: 1,
            step_tags: 2,
            queries: 3,
            cap_log: 0,
        };
        let b_with =
            CastorSecurityBudget::compute(params_small, outer_small, inner_with_prelock).unwrap();
        assert_eq!(b_with.inner.stages[0].list_bound, 1);
        assert_eq!(b_with.gamma_agg_bits, 128.0);

        let inner_no_prelock = RsBeepConfig {
            prelock_points: 0,
            ..inner_with_prelock
        };
        let b_without =
            CastorSecurityBudget::compute(params_small, outer_small, inner_no_prelock).unwrap();
        assert_eq!(b_without.gamma_agg_bits, f64::INFINITY);
    }

    #[test]
    fn castor_roundtrips_across_witness_widths_rates_and_multi_openings() {
        let inner = RsBeepConfig {
            max_final_log_size: 2,
            queries: 8,
            cap_log: 1,
            ..RsBeepConfig::default()
        };
        for log_inv_rate in [1usize, 2] {
            let params = PcsParams::new(10, 3, log_inv_rate, 16, 4, 1).unwrap();
            roundtrip::<F4Poly16>(params, inner, 101 + log_inv_rate as u64);
            roundtrip::<F4Poly32>(params, inner, 201 + log_inv_rate as u64);
            roundtrip::<F4Poly64>(params, inner, 301 + log_inv_rate as u64);
            roundtrip::<F>(params, inner, 401 + log_inv_rate as u64);
        }
        // List-decoding RS-BEEP stages (L > 1) must reject prelock_points = 0.
        let bad_no_prelock = RsBeepConfig {
            prelock_points: 0,
            max_final_log_size: 3,
            queries: 6,
            cap_log: 0,
            ..RsBeepConfig::default()
        };
        let params_list = PcsParams::new(9, 3, 1, 10, 2, 0).unwrap();
        assert!(matches!(
            CastorPcs::setup(params_list, bad_no_prelock, &mut StdRng::seed_from_u64(505)),
            Err(CastorError::InvalidParameters(_))
        ));

        // Genuine singleton-list inner stage (log_cols=2, log_blowup=1 -> n=4, d_true=3, e=1, L=1)
        // allows prelock_points = 0 and roundtrips cleanly.
        let unique_no_prelock = RsBeepConfig {
            log_blowup: 1,
            log_interleave: 1,
            max_final_log_size: 1,
            prelock_points: 0,
            step_tags: 2,
            queries: 3,
            cap_log: 0,
        };
        let params_unique = PcsParams::new(4, 2, 1, 4, 2, 0).unwrap();
        roundtrip::<F4Poly32>(params_unique, unique_no_prelock, 506);
    }

    #[test]
    fn evaluation_matches_direct_lsb_first_mle_on_asymmetric_tables() {
        let direct_mle = |table: &[F], pt: &[F]| -> F {
            table
                .iter()
                .enumerate()
                .map(|(idx, &val)| {
                    let weight: F = pt
                        .iter()
                        .enumerate()
                        .map(|(bit, &z)| if (idx >> bit) & 1 == 0 { F::ONE + z } else { z })
                        .product();
                    val * weight
                })
                .sum()
        };

        // Single-row asymmetric table `[0, 1, 0, 0]` (`ell = 2, log_rows = 0, log_cols = 2`).
        let single_row = [F::ZERO, F::ONE, F::ZERO, F::ZERO];
        let params_1row = PcsParams::new(2, 0, 1, 4, 2, 0).unwrap();
        let inner_1row = RsBeepConfig {
            log_blowup: 1,
            log_interleave: 1,
            max_final_log_size: 1,
            prelock_points: 1,
            step_tags: 2,
            queries: 3,
            cap_log: 0,
        };
        let pcs_1row =
            CastorPcs::setup(params_1row, inner_1row, &mut StdRng::seed_from_u64(701)).unwrap();
        let (cm1, data1) = pcs_1row.commit(single_row.to_vec()).unwrap();
        for pt in [
            [F::ZERO, F::ONE],
            [F::ONE, F::ZERO],
            [F::from_repr(19), F::from_repr(42)],
        ] {
            let mut tr = Transcript::new(b"asymmetric-1row");
            let (y, proof, _) = pcs_1row.eval(&data1, &pt, &mut tr).unwrap();
            assert_eq!(y, direct_mle(&single_row, &pt));
            pcs_1row
                .verify(&cm1, &pt, y, &proof, &mut Transcript::new(b"asymmetric-1row"))
                .unwrap();
        }
        // Explicitly verify LSB-first convention at `(0, 1)`: index 1 has bit0=1, bit1=0.
        assert_eq!(direct_mle(&single_row, &[F::ZERO, F::ONE]), F::ZERO);
        assert_eq!(direct_mle(&single_row, &[F::ONE, F::ZERO]), F::ONE);

        // Multi-row asymmetric table (`ell = 5, log_rows = 2, log_cols = 3`).
        let mut rng = StdRng::seed_from_u64(702);
        let multi: Vec<F> = (0..32).map(|i| F::from_repr(i as u128 * 17 + 3)).collect();
        let pt: Vec<F> = (0..5).map(|_| F::random(&mut rng)).collect();
        let params = PcsParams::new(5, 2, 1, 8, 2, 0).unwrap();
        let inner = RsBeepConfig {
            log_blowup: 2,
            log_interleave: 1,
            max_final_log_size: 2,
            prelock_points: 1,
            step_tags: 2,
            queries: 4,
            cap_log: 0,
        };
        let pcs = CastorPcs::setup(params, inner, &mut StdRng::seed_from_u64(703)).unwrap();
        let (cm, data) = pcs.commit(multi.clone()).unwrap();
        let (y, proof, _) = pcs
            .eval(&data, &pt, &mut Transcript::new(b"asymmetric-multi"))
            .unwrap();
        assert_eq!(y, direct_mle(&multi, &pt));
        pcs.verify(&cm, &pt, y, &proof, &mut Transcript::new(b"asymmetric-multi"))
            .unwrap();
    }

    #[test]
    fn castor_large_l2_tiled_m19_roundtrip() {
        // Exercises L2-tiled QA encoder (`log_cols = 14 > L2_COL_LOG`) and 3-stage RS-BEEP.
        let params = PcsParams::new(19, 5, 1, 24, 6, 0).unwrap();
        let inner = RsBeepConfig {
            max_final_log_size: 5,
            queries: 12,
            ..RsBeepConfig::default()
        };
        roundtrip::<F4Poly32>(params, inner, 909);
    }
}
