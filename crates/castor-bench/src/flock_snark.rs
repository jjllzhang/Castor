//! Table 4 & Figure 3: Unified Flock Boolean-R1CS PIOP (`SHA-256` and `BLAKE3` compression
//! functions) + standalone Remark 5.5 Ring-Switching (`castor::protocols::ring_switch`) + pluggable dense
//! `GF(2^128)` multilinear PCS backends (`Binius`, `Blaze`, `Ligerito`, `FRI-Binius`,
//! `Castor ρ=1/2`, `Castor ρ=1/4`), plus the single-threaded scalar software `Native` baseline.
//!
//! Aligns with manuscript §7.3:
//! - Full power-of-2 padded `BatchMajor` witness (`K_batch = 2^kappa` independent compressions).
//! - 6-variable RS univariate-skip `Zerocheck` (`k_s = 6`, 0-bit PoW) + CSC `Lincheck` (0-bit PoW),
//!   producing `p = 2` prefix-weighted claims (`ab`, `c`).
//! - Standalone Remark 5.5 Ring-Switching (`2 * 127 + 2 * m + 1` field elements) reducing `p = 2`
//!   Boolean claims to ONE standard dense `Poly128` point evaluation `g~(r) = s'`.
//! - Dense PCS share numerator counts ONLY `t_pcs_commit + t_pcs_eval` (strictly excluding
//!   Ring-Switching!), while denominator `T_prove` includes `WitGen + Commit + Zerocheck +
//!   Lincheck + Ring-Switching + Eval`.

use core::mem::size_of;
use std::{array::from_fn, hint::black_box, time::Instant};

use castor::{
    Transcript,
    algebra::fields::Poly128,
    hash::{Blake3Hash, Digest, HashSpec, Sha256Hash},
    protocols::ring_switch::{
        PACKING_DEGREE, PrefixWeightedClaim, RingSwitchProof, ring_switch_prove, ring_switch_verify,
    },
};
use clap::ValueEnum;
use flock_core::{
    lincheck::{
        LincheckGrinding, LincheckProof, SkipPoint,
        prove_padded_capture_z_vec_with_grinding as lincheck_prove,
        verify_with_grinding as lincheck_verify,
    },
    pcs::ring_switch::build_claim_weights,
    r1cs::{BlockR1cs, WitnessLayout},
    zerocheck::{
        ZerocheckGrinding, ZerocheckProof,
        prove_packed_padded_capture_s_hat_v_c_with_grinding as zerocheck_prove,
        verify_with_grinding as zerocheck_verify,
    },
};
use flock_field::F128;
use flock_hash::blake3_compress;
use flock_prover::r1cs_hashes::{
    blake3::{self as flock_blake3, Compression as Blake3Compression},
    sha2::{self as flock_sha2, sha256_compress},
};
use flock_transcript::challenger::{Challenger, FsChallenger};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

use crate::{
    common::{HashChoice, f128_to_poly128, median_f64},
    pcs::{CommittedHandle, DensePcs, PcsProofBlob},
};

/// Standard hash compression function workloads evaluated in Table 4 & Figure 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HashWorkload {
    Sha256,
    Blake3,
}

impl HashWorkload {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Blake3 => "blake3",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Sha256 => "SHA-256",
            Self::Blake3 => "BLAKE3",
        }
    }

    /// Per-instance log2 witness bit count `m_0` (`15` for SHA-256, `14` for BLAKE3).
    pub fn k_log(self) -> usize {
        match self {
            Self::Sha256 => flock_sha2::K_LOG,   // 15
            Self::Blake3 => flock_blake3::K_LOG, // 14
        }
    }

    /// Packed dense `Poly128` polynomial log-length `m = kappa + m_0 - 7`.
    pub fn packed_log_n0(self, kappa: usize) -> usize {
        kappa + self.k_log() - 7
    }
}

/// Pre-generated batch of independent hash compression inputs (generation excluded from timing).
pub enum HashBatchInputs {
    Sha256(Vec<([u32; 8], [u32; 16])>),
    Blake3(Vec<Blake3Compression>),
}

impl HashBatchInputs {
    pub fn generate(workload: HashWorkload, kappa: usize, seed: u64) -> Self {
        let count = 1usize << kappa;
        let mut rng = StdRng::seed_from_u64(seed ^ ((kappa as u64) << 16));
        match workload {
            HashWorkload::Sha256 => {
                let inputs = (0..count)
                    .map(|_| {
                        let h: [u32; 8] = from_fn(|_| rng.random::<u32>());
                        let m: [u32; 16] = from_fn(|_| rng.random::<u32>());
                        (h, m)
                    })
                    .collect();
                Self::Sha256(inputs)
            }
            HashWorkload::Blake3 => {
                let inputs = (0..count)
                    .map(|_| {
                        let cv: [u32; 8] = from_fn(|_| rng.random::<u32>());
                        let m: [u32; 16] = from_fn(|_| rng.random::<u32>());
                        let counter = rng.random::<u32>() as u64;
                        (cv, m, counter, 64u32, 11u32)
                    })
                    .collect();
                Self::Blake3(inputs)
            }
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Sha256(v) => v.len(),
            Self::Blake3(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Measure per-iteration single-threaded (`1T`) scalar software native compression times (ms) over
/// the exact pre-generated input batch (no dedicated SHA-NI/AVX hash instructions, no message
/// padding, output XOR-accumulated into `black_box` to prevent dead-code elimination).
pub fn measure_native_1t_samples(
    inputs: &HashBatchInputs,
    warmup: usize,
    iters: usize,
) -> Vec<f64> {
    let run_once = || -> u32 {
        match inputs {
            HashBatchInputs::Sha256(batch) => {
                let mut acc = 0u32;
                for (h, m) in batch {
                    let out = sha256_compress(h, m);
                    acc ^= out[0] ^ out[7];
                }
                black_box(acc)
            }
            HashBatchInputs::Blake3(batch) => {
                let mut acc = 0u32;
                for (cv, m, counter, blen, flags) in batch {
                    let out = blake3_compress(cv, m, *counter, *blen, *flags);
                    acc ^= out[0] ^ out[7];
                }
                black_box(acc)
            }
        }
    };

    for _ in 0..warmup {
        black_box(run_once());
    }
    let mut samples = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        black_box(run_once());
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples
}

/// Return the median single-threaded (`1T`) scalar software native compression time (ms).
pub fn measure_native_1t_ms(inputs: &HashBatchInputs, warmup: usize, iters: usize) -> f64 {
    let samples = measure_native_1t_samples(inputs, warmup, iters);
    median_f64(&samples)
}

/// Offline circuit setup for Flock's Boolean R1CS (`BlockR1cs` + pre-warmed CSC Lincheck matrix).
pub struct FlockHashCircuit {
    pub workload: HashWorkload,
    pub kappa: usize,
    pub r1cs: BlockR1cs,
    pub statement_digest: [u8; 32],
}

impl FlockHashCircuit {
    pub fn setup(workload: HashWorkload, kappa: usize) -> Self {
        let mut r1cs = match workload {
            HashWorkload::Sha256 => flock_sha2::build_block_r1cs(kappa),
            HashWorkload::Blake3 => flock_blake3::build_block_r1cs(kappa),
        };
        r1cs.layout = WitnessLayout::BatchMajor;
        // Pre-warm CSC transpose & statement digest offline (excluded from prove/verify timing).
        let _ = r1cs.csc_lincheck_circuit();
        let statement_digest = r1cs.statement_digest();
        Self {
            workload,
            kappa,
            r1cs,
            statement_digest,
        }
    }
}

/// Full SNARK proof produced by `Flock PIOP + standalone Ring-Switching + dense PCS`.
pub struct FlockSnarkProof {
    pub commitment: CommittedHandle,
    pub zerocheck: ZerocheckProof,
    pub lincheck: LincheckProof,
    pub ring_switch: RingSwitchProof,
    pub pcs_proof: PcsProofBlob,
}

impl FlockSnarkProof {
    pub fn piop_bytes(&self) -> usize {
        let zc = (self.zerocheck.round1_ab.len()
            + self.zerocheck.round1_c.len()
            + self.zerocheck.multilinear_rounds.len() * 2
            + 3)
            * 16
            + self.zerocheck.grinding_nonces.len() * 8;
        let lc = (self.lincheck.rounds.len() * 2
            + self.lincheck.z_partial.len()
            + self.lincheck.matrix_evals.len() * 2)
            * 16
            + self.lincheck.grinding_nonces.len() * 8;
        zc + lc
    }

    pub fn ring_switch_bytes(&self) -> usize {
        self.ring_switch.size_bytes()
    }

    pub fn cm_bytes(&self) -> usize {
        self.commitment.cm_bytes
    }

    pub fn pcs_pi_bytes(&self) -> usize {
        self.pcs_proof.pi_bytes
    }

    /// Total SNARK proof size (bytes) including `|cm| + |PIOP| + |RingSwitch| + |pi|` (§7.3 Table 4).
    pub fn total_bytes(&self) -> usize {
        self.cm_bytes() + self.piop_bytes() + self.ring_switch_bytes() + self.pcs_pi_bytes()
    }
}

/// Per-phase timing breakdown (ms) for one end-to-end Flock SNARK prove + verify run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlockSnarkTimings {
    pub witgen_ms: f64,
    pub pcs_commit_ms: f64,
    pub zerocheck_ms: f64,
    pub lincheck_ms: f64,
    pub ring_switch_ms: f64,
    pub pcs_eval_ms: f64,
    pub total_prove_ms: f64,
    pub dense_pcs_share_pct: f64,
    pub verify_zc_ms: f64,
    pub verify_lc_ms: f64,
    pub verify_rs_ms: f64,
    pub verify_pcs_ms: f64,
    pub total_verify_ms: f64,
}

#[inline]
fn f128_slice_as_poly128(src: &[F128]) -> &[Poly128] {
    const {
        assert!(size_of::<Poly128>() == size_of::<F128>());
        assert!(core::mem::align_of::<Poly128>() >= core::mem::align_of::<F128>());
        assert!(cfg!(target_endian = "little"));
    }
    // SAFETY: Both are identical 16-byte little-endian `(lo: u64, hi: u64)` representations of
    // `GF(2)[X]/(X^128 + X^7 + X^2 + X + 1)`.
    unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<Poly128>(), src.len()) }
}

fn build_prefix_claim(
    z_skip: SkipPoint,
    x_inner_bit6: F128,
    suffix: &[F128],
    value: F128,
) -> PrefixWeightedClaim {
    let zeta = match z_skip {
        SkipPoint::Phi8(z) => z,
        _ => panic!("expected RS Phi8 univariate skip point"),
    };
    let w_f128 = build_claim_weights(zeta, x_inner_bit6);
    assert_eq!(w_f128.len(), PACKING_DEGREE);
    let mut prefix_weights = [Poly128::ZERO; PACKING_DEGREE];
    for i in 0..PACKING_DEGREE {
        prefix_weights[i] = f128_to_poly128(w_f128[i]);
    }
    let suffix_point: Vec<Poly128> = suffix.iter().copied().map(f128_to_poly128).collect();
    PrefixWeightedClaim {
        prefix_weights,
        suffix_point,
        value: f128_to_poly128(value),
    }
}

fn sample_frontend_digest(ch: &mut FsChallenger) -> Digest {
    let pair = ch.sample_f128_vec(2);
    let mut out = [0u8; 32];
    out[..8].copy_from_slice(&pair[0].lo.to_le_bytes());
    out[8..16].copy_from_slice(&pair[0].hi.to_le_bytes());
    out[16..24].copy_from_slice(&pair[1].lo.to_le_bytes());
    out[24..32].copy_from_slice(&pair[1].hi.to_le_bytes());
    out
}

fn commitment_binding_tag(
    circuit: &FlockHashCircuit,
    pcs: &dyn DensePcs,
    cm: &CommittedHandle,
    hash: HashChoice,
) -> [u8; 32] {
    let mut payload = Vec::with_capacity(96);
    payload.extend_from_slice(b"castor-flock-cm-bind-v1");
    payload.extend_from_slice(&circuit.statement_digest);
    payload.extend_from_slice(pcs.scheme().id().as_bytes());
    payload.extend_from_slice(&(cm.cm_bytes as u64).to_le_bytes());
    payload.extend_from_slice(&cm.cm_digest);
    match hash {
        HashChoice::Blake3 => Blake3Hash::hash_bytes(&payload),
        HashChoice::Sha256 => Sha256Hash::hash_bytes(&payload),
    }
}

fn ring_switch_prove_typed<H: HashSpec>(
    z_poly: &[Poly128],
    param_id: &Digest,
    cm_tag: &[u8],
    ell_0: &Digest,
    frontend_digest: &Digest,
    claims: &[PrefixWeightedClaim],
) -> Result<(RingSwitchProof, Vec<Poly128>, Poly128, Digest), String> {
    let mut tr = Transcript::<H>::new(b"castor-flock-ring-switch-v1");
    let (proof, reduced) = ring_switch_prove(
        z_poly,
        param_id,
        cm_tag,
        ell_0,
        frontend_digest,
        claims,
        &mut tr,
    )
    .map_err(|e| format!("ring_switch_prove failed: {e}"))?;
    Ok((proof, reduced.point, reduced.value, tr.chain_digest()))
}

fn ring_switch_verify_typed<H: HashSpec>(
    param_id: &Digest,
    cm_tag: &[u8],
    ell_0: &Digest,
    frontend_digest: &Digest,
    claims: &[PrefixWeightedClaim],
    proof: &RingSwitchProof,
) -> Result<(Vec<Poly128>, Poly128, Digest), String> {
    let mut tr = Transcript::<H>::new(b"castor-flock-ring-switch-v1");
    let reduced = ring_switch_verify(
        param_id,
        cm_tag,
        ell_0,
        frontend_digest,
        claims,
        proof,
        &mut tr,
    )
    .map_err(|e| format!("ring_switch_verify failed: {e}"))?;
    Ok((reduced.point, reduced.value, tr.chain_digest()))
}

fn run_ring_switch_prove(
    hash: HashChoice,
    z_poly: &[Poly128],
    param_id: &Digest,
    cm_tag: &[u8],
    ell_0: &Digest,
    frontend_digest: &Digest,
    claims: &[PrefixWeightedClaim],
) -> Result<(RingSwitchProof, Vec<Poly128>, Poly128, Digest), String> {
    match hash {
        HashChoice::Blake3 => ring_switch_prove_typed::<Blake3Hash>(
            z_poly,
            param_id,
            cm_tag,
            ell_0,
            frontend_digest,
            claims,
        ),
        HashChoice::Sha256 => ring_switch_prove_typed::<Sha256Hash>(
            z_poly,
            param_id,
            cm_tag,
            ell_0,
            frontend_digest,
            claims,
        ),
    }
}

fn run_ring_switch_verify(
    hash: HashChoice,
    param_id: &Digest,
    cm_tag: &[u8],
    ell_0: &Digest,
    frontend_digest: &Digest,
    claims: &[PrefixWeightedClaim],
    proof: &RingSwitchProof,
) -> Result<(Vec<Poly128>, Poly128, Digest), String> {
    match hash {
        HashChoice::Blake3 => ring_switch_verify_typed::<Blake3Hash>(
            param_id,
            cm_tag,
            ell_0,
            frontend_digest,
            claims,
            proof,
        ),
        HashChoice::Sha256 => ring_switch_verify_typed::<Sha256Hash>(
            param_id,
            cm_tag,
            ell_0,
            frontend_digest,
            claims,
            proof,
        ),
    }
}

/// Run end-to-end Flock SNARK proving for one batch of hash compressions on any `DensePcs` backend.
pub fn prove_flock_snark(
    circuit: &FlockHashCircuit,
    inputs: &HashBatchInputs,
    pcs: &dyn DensePcs,
    hash: HashChoice,
) -> Result<(FlockSnarkProof, FlockSnarkTimings), String> {
    let r1cs = &circuit.r1cs;
    assert_eq!(
        pcs.log_n(),
        r1cs.m - 7,
        "PCS log_n must equal packed witness log length"
    );

    // 1. Witness generation (BatchMajor packed z, a, b, and lincheck stripe).
    let t_wit = Instant::now();
    let (z_packed, a_packed_f128, b_packed_f128, z_lincheck) = match inputs {
        HashBatchInputs::Sha256(batch) => {
            flock_sha2::generate_witness_batch_major(batch, circuit.kappa)
        }
        HashBatchInputs::Blake3(batch) => {
            flock_blake3::generate_witness_batch_major(batch, circuit.kappa)
        }
    };
    let witgen_ms = t_wit.elapsed().as_secs_f64() * 1e3;

    let z_poly = f128_slice_as_poly128(&z_packed);
    // Witness basis preparation outside timed commit (no-op for Poly128 backends; tower iso for FRI-Binius).
    let prep = pcs.prepare_witness(z_poly);

    // 2. Dense PCS Commit on packed witness `g in GF(2^128)^{N_0}`.
    let (commitment, pcs_commit_ms, _) = pcs.commit(z_poly, &prep)?;
    let cm_tag = commitment_binding_tag(circuit, pcs, &commitment, hash);

    // 3. Flock Zerocheck (k_s = 6 RS univariate skip, 0-bit PoW, C = I => c aliases z).
    let mut ch = FsChallenger::with_hash(b"castor-flock-snark-v1", hash.to_flock());
    ch.observe_bytes(&circuit.statement_digest);
    ch.observe_bytes(&cm_tag);

    let as_bytes = |v: &[F128]| -> &[u8] {
        unsafe { core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * size_of::<F128>()) }
    };
    let padding = r1cs.padding_spec();
    let t_zc = Instant::now();
    let (zc_proof, zc_claim, _s_hat_v_c) = zerocheck_prove(
        as_bytes(&a_packed_f128),
        as_bytes(&b_packed_f128),
        as_bytes(&z_packed),
        r1cs.m,
        &padding,
        ZerocheckGrinding::disabled(),
        &mut ch,
    );
    let zerocheck_ms = t_zc.elapsed().as_secs_f64() * 1e3;
    drop(a_packed_f128);
    drop(b_packed_f128);

    // 4. Flock CSC Lincheck (0-bit PoW).
    let t_lc = Instant::now();
    let x_ab =
        r1cs.x_ab_from_multilinear_values(SkipPoint::Phi8(zc_claim.z), &zc_claim.mlv_challenges);
    let (lc_proof, lc_claim, _z_vec_pre) = lincheck_prove(
        &z_lincheck,
        r1cs.m,
        r1cs.k_log,
        r1cs.k_skip,
        r1cs.useful_bits,
        r1cs.csc_lincheck_circuit(),
        &x_ab,
        LincheckGrinding::disabled(),
        &mut ch,
    );
    let lincheck_ms = t_lc.elapsed().as_secs_f64() * 1e3;
    drop(z_lincheck);

    let frontend_digest = sample_frontend_digest(&mut ch);

    // 5. Extract the p = 2 prefix-weighted claims (ab, c) and run standalone Remark 5.5 Ring-Switching.
    let t_rs = Instant::now();
    let ab_pt = r1cs.ab_claim_point(lc_claim.r_inner_skip, &lc_claim.r_inner_rest, &x_ab.x_outer);
    let c_pt = r1cs.c_claim_point(SkipPoint::Phi8(zc_claim.z), &zc_claim.r_rest);
    let claim_ab = build_prefix_claim(
        ab_pt.z_skip,
        ab_pt.x_inner_rest[0],
        &ab_pt.x_outer,
        lc_claim.w,
    );
    let claim_c = build_prefix_claim(
        c_pt.z_skip,
        c_pt.x_inner_rest[0],
        &c_pt.x_outer,
        zc_claim.c_eval,
    );
    let claims = [claim_ab, claim_c];

    let (rs_proof, reduced_point, reduced_value, rs_end_digest) = run_ring_switch_prove(
        hash,
        z_poly,
        &circuit.statement_digest,
        &cm_tag,
        &commitment.cm_ell0,
        &frontend_digest,
        &claims,
    )?;
    let ring_switch_ms = t_rs.elapsed().as_secs_f64() * 1e3;

    // 6. Single dense PCS Eval on `(reduced_point, reduced_value)` bound to `rs_end_digest`.
    let (eval_val, pcs_proof, pcs_eval_ms, _) =
        pcs.eval(&commitment, z_poly, &prep, &reduced_point, &rs_end_digest)?;
    if eval_val != reduced_value {
        return Err(format!(
            "Ring-Switching reduced value {:?} != dense PCS eval {:?}",
            reduced_value, eval_val
        ));
    }

    let total_prove_ms =
        witgen_ms + pcs_commit_ms + zerocheck_ms + lincheck_ms + ring_switch_ms + pcs_eval_ms;
    // Manuscript §7.3 Table 4 footnote: numerator counts ONLY dense PCS `Commit + Eval`
    // (strictly excluding Ring-Switching); denominator is full `T_prove` (including Ring-Switching).
    let dense_pcs_share_pct = 100.0 * (pcs_commit_ms + pcs_eval_ms) / total_prove_ms;

    let timings = FlockSnarkTimings {
        witgen_ms,
        pcs_commit_ms,
        zerocheck_ms,
        lincheck_ms,
        ring_switch_ms,
        pcs_eval_ms,
        total_prove_ms,
        dense_pcs_share_pct,
        verify_zc_ms: 0.0,
        verify_lc_ms: 0.0,
        verify_rs_ms: 0.0,
        verify_pcs_ms: 0.0,
        total_verify_ms: 0.0,
    };

    Ok((
        FlockSnarkProof {
            commitment,
            zerocheck: zc_proof,
            lincheck: lc_proof,
            ring_switch: rs_proof,
            pcs_proof,
        },
        timings,
    ))
}

/// Verify an end-to-end Flock SNARK proof (should be invoked on a 1-thread pool for honest 1T timing).
pub fn verify_flock_snark(
    circuit: &FlockHashCircuit,
    pcs: &dyn DensePcs,
    proof: &FlockSnarkProof,
    hash: HashChoice,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let r1cs = &circuit.r1cs;
    let cm_tag = commitment_binding_tag(circuit, pcs, &proof.commitment, hash);

    let mut ch = FsChallenger::with_hash(b"castor-flock-snark-v1", hash.to_flock());
    ch.observe_bytes(&circuit.statement_digest);
    ch.observe_bytes(&cm_tag);

    let t_zc = Instant::now();
    let zc_claim = zerocheck_verify(
        r1cs.m,
        &proof.zerocheck,
        ZerocheckGrinding::disabled(),
        &mut ch,
    )
    .map_err(|e| format!("Flock zerocheck verify failed: {e:?}"))?;
    let verify_zc_ms = t_zc.elapsed().as_secs_f64() * 1e3;

    let t_lc = Instant::now();
    let x_ab =
        r1cs.x_ab_from_multilinear_values(SkipPoint::Phi8(zc_claim.z), &zc_claim.mlv_challenges);
    let lc_claim = lincheck_verify(
        r1cs.m,
        r1cs.k_log,
        r1cs.k_skip,
        r1cs.csc_lincheck_circuit(),
        &x_ab,
        zc_claim.a_eval,
        zc_claim.b_eval,
        &proof.lincheck,
        LincheckGrinding::disabled(),
        &mut ch,
    )
    .map_err(|e| format!("Flock lincheck verify failed: {e:?}"))?;
    let verify_lc_ms = t_lc.elapsed().as_secs_f64() * 1e3;

    let frontend_digest = sample_frontend_digest(&mut ch);

    let t_rs = Instant::now();
    let ab_pt = r1cs.ab_claim_point(lc_claim.r_inner_skip, &lc_claim.r_inner_rest, &x_ab.x_outer);
    let c_pt = r1cs.c_claim_point(SkipPoint::Phi8(zc_claim.z), &zc_claim.r_rest);
    let claim_ab = build_prefix_claim(
        ab_pt.z_skip,
        ab_pt.x_inner_rest[0],
        &ab_pt.x_outer,
        lc_claim.w,
    );
    let claim_c = build_prefix_claim(
        c_pt.z_skip,
        c_pt.x_inner_rest[0],
        &c_pt.x_outer,
        zc_claim.c_eval,
    );
    let claims = [claim_ab, claim_c];

    let (reduced_point, reduced_value, rs_end_digest) = run_ring_switch_verify(
        hash,
        &circuit.statement_digest,
        &cm_tag,
        &proof.commitment.cm_ell0,
        &frontend_digest,
        &claims,
        &proof.ring_switch,
    )?;
    let verify_rs_ms = t_rs.elapsed().as_secs_f64() * 1e3;

    let verify_pcs_ms = pcs.verify(
        &proof.commitment,
        &reduced_point,
        reduced_value,
        &proof.pcs_proof,
        &rs_end_digest,
    )?;

    let total_verify_ms = verify_zc_ms + verify_lc_ms + verify_rs_ms + verify_pcs_ms;
    Ok((
        verify_zc_ms,
        verify_lc_ms,
        verify_rs_ms,
        verify_pcs_ms,
        total_verify_ms,
    ))
}

#[cfg(test)]
mod tests {
    use castor::InnerSchedulePreset;

    use super::*;
    use crate::pcs::{PcsBackendConfig, PcsScheme, blaze::BlazePcs, build_pcs};

    #[test]
    fn flock_snark_end_to_end_sha256_and_blake3_across_all_pcs_backends() {
        // kappa = 9 => BLAKE3: m=23, packed N_0 = 2^16; SHA-256: m=24, packed N_0 = 2^17.
        // Valid across Binius, Ligerito Fast100, FRI-Binius, Castor (1/2 & 1/4), and unchecked Blaze.
        let kappa = 9usize;
        for workload in [HashWorkload::Blake3, HashWorkload::Sha256] {
            let circuit = FlockHashCircuit::setup(workload, kappa);
            let inputs = HashBatchInputs::generate(workload, kappa, 0x51A2_B300);
            let native_ms = measure_native_1t_ms(&inputs, 1, 1);
            assert!(native_ms > 0.0);

            let log_n0 = workload.packed_log_n0(kappa);
            let cfg = PcsBackendConfig {
                hash: HashChoice::Blake3,
                schedule: InnerSchedulePreset::Balanced,
                target_security_bits: 100,
                castor_log_rows: 5,
                seed: 20261119,
            };

            let backends: Vec<Box<dyn DensePcs>> = vec![
                build_pcs(PcsScheme::Binius, log_n0, cfg).expect("Binius"),
                Box::new(BlazePcs::new_unchecked_for_test(log_n0, cfg)),
                build_pcs(PcsScheme::Ligerito, log_n0, cfg).expect("Ligerito"),
                build_pcs(PcsScheme::FriBinius, log_n0, cfg).expect("FRI-Binius"),
                build_pcs(PcsScheme::CastorHalf, log_n0, cfg).expect("Castor 1/2"),
                build_pcs(PcsScheme::CastorQuarter, log_n0, cfg).expect("Castor 1/4"),
            ];

            for pcs in backends {
                let tag = format!("{:?}/{:?}", workload, pcs.scheme());
                let (proof, timings) =
                    prove_flock_snark(&circuit, &inputs, pcs.as_ref(), cfg.hash).expect(&tag);
                if matches!(
                    pcs.scheme(),
                    PcsScheme::CastorHalf | PcsScheme::CastorQuarter
                ) {
                    assert_ne!(proof.commitment.cm_ell0, [0u8; 32]);
                }
                assert!(timings.dense_pcs_share_pct > 0.0 && timings.dense_pcs_share_pct < 100.0);
                assert!(proof.total_bytes() > proof.pcs_pi_bytes());
                verify_flock_snark(&circuit, pcs.as_ref(), &proof, cfg.hash)
                    .unwrap_or_else(|e| panic!("Flock SNARK verify failed for {tag}: {e}"));
            }
        }
    }
}
