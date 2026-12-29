//! Standalone Ring-Switching reduction for narrow binary-field witnesses.
//!
//! Supports `K = F_2`, `tau = 7`, `D = 128` `BatchMajor` packing and `p >= 1` prefix-weighted
//! evaluation claims.
//!
//! Packing convention (bit-for-bit identical to `succinctlabs/flock::pcs::pack`):
//! - Witness `f: {0, 1}^mu -> F_2` (`mu >= 7`, `m = mu - 7`, `N_0 = 2^m`) is packed in
//!   polynomial basis `(beta_a = X^a)_{a=0..128}` of `Poly128 = F_2[X]/(X^128 + X^7 + X^2 + X + 1)`:
//!   `bit a of g[w] == f[w * 128 + a]` for `w in 0..2^m`, `a in 0..128`.
//!
//! Communication overhead beyond one underlying dense PCS `Eval` at `(r, s')`:
//! - Strictly `p * (128 - 1) + 2 * m + 1` elements of `Poly128`.
//! - Prover extra time: `O(p * N_0)` (Method-of-Four-Russians bit-slice fold + byte-LUT `A(w)`
//!   + AVX-512 quadratic sumcheck).
//! - Verifier extra time: `O(p * (m + 1))` via `F_{2^128} ⊗_{F_2} F_{2^128}` tensor algebra.

use p3_maybe_rayon::prelude::*;

use crate::{
    CastorError, ChallengeField as F, Transcript,
    algebra::{
        fields::BinaryField,
        multilinear::{dot, eq_table},
    },
    buffer::{assume_init_vec, huge_uninit_vec},
    hash::{Digest, HashSpec},
    protocols::merkle::write_fields,
};

/// Packing log-degree `tau = 7` (`[F_{2^128} : F_2] = D = 128`).
pub const LOG_PACKING: usize = 7;
/// Packing degree `D = 128`.
pub const PACKING_DEGREE: usize = 1 << LOG_PACKING;

/// Pack a Boolean witness `bits` of length `2^mu` (`mu >= 7`) into `2^(mu - 7)` `Poly128` elements:
/// `bit a of out[w] == bits[w * 128 + a]`.
pub fn pack_bits_batch_major(bits: &[bool]) -> Vec<F> {
    assert!(bits.len().is_power_of_two() && bits.len() >= PACKING_DEGREE);
    let n_packed = bits.len() >> LOG_PACKING;
    // SAFETY: `bool` is 1 byte holding 0x00 or 0x01.
    let bytes: &[u8] =
        unsafe { core::slice::from_raw_parts(bits.as_ptr().cast::<u8>(), bits.len()) };

    #[inline(always)]
    fn pack64(b: &[u8]) -> u64 {
        let mut w = 0u64;
        for (i, ch) in b.as_chunks::<8>().0.iter().enumerate() {
            let x = u64::from_le_bytes(*ch);
            w |= (x.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * i);
        }
        w
    }

    let one = |w: usize| -> F {
        let base = w << LOG_PACKING;
        let lo = pack64(&bytes[base..base + 64]);
        let hi = pack64(&bytes[base + 64..base + 128]);
        F::from_repr(u128::from(lo) | (u128::from(hi) << 64))
    };

    if n_packed >= 4096 {
        (0..n_packed).into_par_iter().map(one).collect()
    } else {
        (0..n_packed).map(one).collect()
    }
}

/// Unpack `2^(mu - 7)` `Poly128` elements back to `2^mu` Boolean values.
pub fn unpack_bits_batch_major(packed: &[F]) -> Vec<bool> {
    let mut out = vec![false; packed.len() << LOG_PACKING];
    for (w, elem) in packed.iter().enumerate() {
        let raw = elem.to_repr();
        let lo = raw as u64;
        let hi = (raw >> 64) as u64;
        let base = w << LOG_PACKING;
        for r in 0..64 {
            out[base | r] = ((lo >> r) & 1) == 1;
        }
        for r in 0..64 {
            out[base | 64 | r] = ((hi >> r) & 1) == 1;
        }
    }
    out
}

/// A prefix-weighted evaluation claim on a Boolean multilinear witness `f(a, w) in F_2`:
/// `sum_{a=0..128} prefix_weights[a] * sum_{w=0..2^m} eq(suffix_point, w) * f(a, w) == value`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixWeightedClaim {
    /// Nonzero public prefix weights `u^{(iota)} in F^{128} \ {0}`.
    pub prefix_weights: [F; PACKING_DEGREE],
    /// Suffix multilinear evaluation point `v^{(iota)} in F^m`.
    pub suffix_point: Vec<F>,
    /// Claimed scalar value `y^{(iota)} in F`.
    pub value: F,
}

impl PrefixWeightedClaim {
    /// Build a standard multilinear evaluation claim `f~(point) == value` (`p = 1` case).
    ///
    /// `point[0..7]` are the low 7 (packed) variables, `point[7..]` are the `m` suffix variables.
    pub fn from_mle_point(point: &[F], value: F) -> Result<Self, CastorError> {
        if point.len() < LOG_PACKING {
            return Err(CastorError::InvalidInput(
                "MLE point must have at least 7 variables for F_2 -> F_{2^128} packing",
            ));
        }
        let (prefix_pt, suffix_pt) = point.split_at(LOG_PACKING);
        let eq_p = eq_table(prefix_pt);
        let mut prefix_weights = [F::ZERO; PACKING_DEGREE];
        prefix_weights.copy_from_slice(&eq_p);
        Ok(Self {
            prefix_weights,
            suffix_point: suffix_pt.to_vec(),
            value,
        })
    }

    /// Build a Flock univariate-skip (`k_s = 6`) prefix-weighted claim:
    /// `prefix_weights[i] = skip_weights[i & 63] * eq(x_outer_0, (i >> 6) & 1)`.
    pub fn from_skip_weights(
        skip_weights: &[F; 64],
        x_outer_0: F,
        suffix_point: Vec<F>,
        value: F,
    ) -> Self {
        let eq_lo = F::ONE + x_outer_0;
        let eq_hi = x_outer_0;
        let mut prefix_weights = [F::ZERO; PACKING_DEGREE];
        for i in 0..64 {
            prefix_weights[i] = skip_weights[i] * eq_lo;
            prefix_weights[64 + i] = skip_weights[i] * eq_hi;
        }
        Self {
            prefix_weights,
            suffix_point,
            value,
        }
    }
}

/// Ring-switching reduction proof reducing `p >= 1` prefix-weighted Boolean claims into a single
/// dense `Poly128` multilinear evaluation claim `g~(r) == packed_eval`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RingSwitchProof {
    /// For each claim `iota in 0..p`, the `127` partial evaluations `s^{(iota)}_a` omitting the
    /// lexicographically first index `a_0` where `prefix_weights[a_0] != 0`.
    pub partials: Vec<Vec<F>>,
    /// `m` rounds of quadratic sumcheck messages `[g_0, g_2]` for `sum_w A(w) g(w) = s_mix`.
    pub sumcheck: Vec<[F; 2]>,
    /// Final packed multilinear evaluation `s' = g~(r)` handed to the dense PCS.
    pub packed_eval: F,
}

impl RingSwitchProof {
    /// Exact serialized byte size: `(p * 127 + 2 * m + 1) * 16` bytes.
    pub fn size_bytes(&self) -> usize {
        let p_elems: usize = self.partials.iter().map(Vec::len).sum();
        (p_elems + 2 * self.sumcheck.len() + 1) * F::NUM_BYTES
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size_bytes());
        for part in &self.partials {
            write_fields(part, &mut out);
        }
        write_fields(self.sumcheck.as_flattened(), &mut out);
        write_fields(&[self.packed_eval], &mut out);
        out
    }
}

/// Result of a Ring-Switching reduction: the derived dense PCS evaluation point `r in F^m` and
/// claimed value `s' = g~(r)` bound into the chained transcript.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReducedDenseClaim {
    pub point: Vec<F>,
    pub value: F,
}

/// Bind the Ring-Switching header into the chained Fiat-Shamir transcript.
fn bind_ring_switch_header<H: HashSpec>(
    transcript: &mut Transcript<H>,
    param_id: &Digest,
    commitment_bytes: &[u8],
    ell_0: &Digest,
    frontend_digest: &[u8],
    claims: &[PrefixWeightedClaim],
) {
    transcript.absorb(b"ring-switch/v4/param-id", param_id);
    transcript.absorb(b"ring-switch/v4/commitment", commitment_bytes);
    transcript.absorb(b"ring-switch/v4/ell0", ell_0);
    transcript.absorb(b"ring-switch/v4/frontend", frontend_digest);
    transcript.absorb_u64(b"ring-switch/v4/num-claims", claims.len() as u64);
    for cl in claims {
        transcript.absorb_fields(b"ring-switch/v4/prefix-weights", &cl.prefix_weights);
        transcript.absorb_fields(b"ring-switch/v4/suffix-point", &cl.suffix_point);
        transcript.absorb_fields(b"ring-switch/v4/claim-value", &[cl.value]);
    }
}

/// Execute the standalone Ring-Switching prover over `packed_witness` (`N_0 = 2^m` elements of
/// `Poly128`) for `p >= 1` prefix-weighted claims.
///
/// Leaves `transcript` with an empty pending buffer right after the `m`-th sumcheck challenge
/// `r_m`, ready to hand off its final chained digest together with `(reduced.point, reduced.value)`
/// to the underlying dense PCS `Eval`.
pub fn ring_switch_prove<H: HashSpec>(
    packed_witness: &[F],
    param_id: &Digest,
    commitment_bytes: &[u8],
    ell_0: &Digest,
    frontend_digest: &[u8],
    claims: &[PrefixWeightedClaim],
    transcript: &mut Transcript<H>,
) -> Result<(RingSwitchProof, ReducedDenseClaim), CastorError> {
    use CastorError::InvalidInput;
    if claims.is_empty() {
        return Err(InvalidInput("ring_switch requires at least one claim"));
    }
    let n0 = packed_witness.len();
    if !n0.is_power_of_two() {
        return Err(InvalidInput("packed_witness length must be a power of two"));
    }
    let m = n0.ilog2() as usize;
    let mut first_nz = Vec::with_capacity(claims.len());
    for cl in claims {
        if cl.suffix_point.len() != m {
            return Err(InvalidInput(
                "suffix_point dimension does not match packed_witness",
            ));
        }
        let pos = cl
            .prefix_weights
            .iter()
            .position(|&u| u != F::ZERO)
            .ok_or(InvalidInput("prefix_weights must be nonzero"))?;
        first_nz.push(pos);
    }

    bind_ring_switch_header(
        transcript,
        param_id,
        commitment_bytes,
        ell_0,
        frontend_digest,
        claims,
    );

    // Step 1: compute `eq(v^{(iota)})` and fold all 128 bit-slices via Method of Four Russians.
    let eq_tables: Vec<Vec<F>> = claims.iter().map(|cl| eq_table(&cl.suffix_point)).collect();
    let eq_refs: Vec<&[F]> = eq_tables.iter().map(Vec::as_slice).collect();
    let all_s = fold_bit_slices_m4r(packed_witness, &eq_refs);

    let mut partials = Vec::with_capacity(claims.len());
    for (iota, s_full) in all_s.iter().enumerate() {
        let skip_idx = first_nz[iota];
        let mut sent = Vec::with_capacity(PACKING_DEGREE - 1);
        for (a, &val) in s_full.iter().enumerate() {
            if a != skip_idx {
                sent.push(val);
            }
        }
        transcript.absorb_fields(b"ring-switch/v4/partials", &sent);
        partials.push(sent);
    }

    // Step 2: mixing round (`xi in F^7`, plus `gamma in F^p` when `p > 1`).
    let p = claims.len();
    let mix_draw = transcript.fields(
        b"ring-switch/v4/mix",
        LOG_PACKING + if p > 1 { p } else { 0 },
    );
    let xi = &mix_draw[..LOG_PACKING];
    let gammas: Vec<F> = if p == 1 {
        vec![F::ONE]
    } else {
        mix_draw[LOG_PACKING..].to_vec()
    };
    let eq_xi = eq_table(xi);

    // Build combined weight table `A[w] = sum_iota gamma_iota * sum_b eq_xi[b] * [eq(v^{(iota)}, w)]_b`
    // via GFNI/AVX-512 F_2-linear transform (falling back to 16-byte LUT on non-GFNI targets),
    // then immediately drop `eq_tables` before sumcheck to cut peak memory.
    let a_vec = build_combined_a_table(&eq_refs, &eq_xi, &gammas);
    drop(eq_tables);

    // Step 3: `m`-round quadratic sumcheck on `sum_w A(w) * g(w) = s_mix` (low-bit first).
    // Round 0 reads borrowed `packed_witness` directly (zero 1 GiB witness clone!), and every
    // subsequent round fuses folding the previous round with measuring the next round in one pass.
    let mut sumcheck = Vec::with_capacity(m);
    let mut r_point = Vec::with_capacity(m);
    let packed_eval = if m == 0 {
        packed_witness[0]
    } else {
        let mut msg = quad_sumcheck_measure(&a_vec, packed_witness);
        transcript.absorb_fields(b"ring-switch/v4/sc-msg", &msg);
        let r0 = transcript.field(b"ring-switch/v4/sc-r");
        sumcheck.push(msg);
        r_point.push(r0);
        if m == 1 {
            packed_witness[0] + r0 * (packed_witness[0] + packed_witness[1])
        } else {
            let (mut next_a, mut next_g, next_msg) =
                quad_sumcheck_fold_and_measure(&a_vec, packed_witness, r0);
            drop(a_vec);
            msg = next_msg;
            for round in 1..m {
                transcript.absorb_fields(b"ring-switch/v4/sc-msg", &msg);
                let r_j = transcript.field(b"ring-switch/v4/sc-r");
                sumcheck.push(msg);
                r_point.push(r_j);
                if round + 1 < m {
                    let (na, ng, nm) = quad_sumcheck_fold_and_measure(&next_a, &next_g, r_j);
                    next_a = na;
                    next_g = ng;
                    msg = nm;
                } else {
                    let g0 = next_g[0];
                    let g1 = next_g[1];
                    next_g[0] = g0 + r_j * (g0 + g1);
                }
            }
            next_g[0]
        }
    };

    Ok((
        RingSwitchProof {
            partials,
            sumcheck,
            packed_eval,
        },
        ReducedDenseClaim {
            point: r_point,
            value: packed_eval,
        },
    ))
}

/// Execute the standalone Ring-Switching verifier in `O(p * (m + 1))` time using `F ⊗_{F_2} F`.
///
/// On success, returns the reduced dense PCS claim `(r, s')` and leaves `transcript` synchronized
/// with the prover for the subsequent dense PCS `verify` call.
pub fn ring_switch_verify<H: HashSpec>(
    param_id: &Digest,
    commitment_bytes: &[u8],
    ell_0: &Digest,
    frontend_digest: &[u8],
    claims: &[PrefixWeightedClaim],
    proof: &RingSwitchProof,
    transcript: &mut Transcript<H>,
) -> Result<ReducedDenseClaim, CastorError> {
    use CastorError::{InvalidInput, InvalidProof};
    if claims.is_empty() {
        return Err(InvalidInput(
            "ring_switch_verify requires at least one claim",
        ));
    }
    let m = claims[0].suffix_point.len();
    for cl in claims {
        if cl.suffix_point.len() != m {
            return Err(InvalidInput("inconsistent suffix_point dimensions"));
        }
    }
    if proof.partials.len() != claims.len() || proof.sumcheck.len() != m {
        return Err(InvalidProof("ring-switch proof shape mismatch"));
    }
    let mut first_nz = Vec::with_capacity(claims.len());
    for (iota, cl) in claims.iter().enumerate() {
        if proof.partials[iota].len() != PACKING_DEGREE - 1 {
            return Err(InvalidProof("ring-switch partials length mismatch"));
        }
        let pos = cl
            .prefix_weights
            .iter()
            .position(|&u| u != F::ZERO)
            .ok_or(InvalidInput("prefix_weights must be nonzero"))?;
        first_nz.push(pos);
    }

    bind_ring_switch_header(
        transcript,
        param_id,
        commitment_bytes,
        ell_0,
        frontend_digest,
        claims,
    );

    // Step 1: recover omitted `s_{first_nz}` from `sum_a u_a s_a = y` and transpose to `t_b`.
    let mut all_t = Vec::with_capacity(claims.len());
    for (iota, cl) in claims.iter().enumerate() {
        let sent = &proof.partials[iota];
        transcript.absorb_fields(b"ring-switch/v4/partials", sent);

        let skip_idx = first_nz[iota];
        let mut s_full = [F::ZERO; PACKING_DEGREE];
        let mut partial_sum = F::ZERO;
        let mut cursor = 0usize;
        for (a, slot) in s_full.iter_mut().enumerate() {
            if a == skip_idx {
                continue;
            }
            let val = sent[cursor];
            cursor += 1;
            *slot = val;
            partial_sum += cl.prefix_weights[a] * val;
        }
        let inv_u0 = cl.prefix_weights[skip_idx]
            .try_inverse()
            .expect("first nonzero weight is invertible");
        s_full[skip_idx] = (cl.value + partial_sum) * inv_u0;

        transpose_128x128(&mut s_full);
        all_t.push(s_full);
    }

    // Step 2: mixing round.
    let p = claims.len();
    let mix_draw = transcript.fields(
        b"ring-switch/v4/mix",
        LOG_PACKING + if p > 1 { p } else { 0 },
    );
    let xi = &mix_draw[..LOG_PACKING];
    let gammas: Vec<F> = if p == 1 {
        vec![F::ONE]
    } else {
        mix_draw[LOG_PACKING..].to_vec()
    };
    let eq_xi = eq_table(xi);

    let mut cur_claim = F::ZERO;
    for (t, &g) in all_t.iter().zip(&gammas) {
        cur_claim += g * dot(&eq_xi, t);
    }

    // Step 3: replay `m`-round quadratic sumcheck.
    let mut r_point = Vec::with_capacity(m);
    for &[c0, c2] in &proof.sumcheck {
        transcript.absorb_fields(b"ring-switch/v4/sc-msg", &[c0, c2]);
        let r_j = transcript.field(b"ring-switch/v4/sc-r");
        cur_claim = c0 + r_j * (cur_claim + c2 + r_j * c2);
        r_point.push(r_j);
    }

    // Evaluate `A~(r) = sum_iota gamma_iota * sum_b eq_xi[b] * e^{(iota)}_b` via `F ⊗_{F_2} F`.
    let mut a_at_r = F::ZERO;
    for (cl, &g) in claims.iter().zip(&gammas) {
        let e_vec = eval_tensor_eq(&cl.suffix_point, &r_point);
        a_at_r += g * dot(&eq_xi, &e_vec);
    }

    if cur_claim != a_at_r * proof.packed_eval {
        return Err(InvalidProof("ring-switch final sumcheck check failed"));
    }

    Ok(ReducedDenseClaim {
        point: r_point,
        value: proof.packed_eval,
    })
}

/// Evaluate `prod_{j=0..m} ((1 + v_j) ⊗ (1 + r_j) + v_j ⊗ r_j) = sum_{b=0..128} beta_b ⊗ e_b`
/// in `F_{2^128} ⊗_{F_2} F_{2^128}`, returning `[e_0, ..., e_{127}]` in `O(m)` tensor ops.
fn eval_tensor_eq(v: &[F], r: &[F]) -> [F; PACKING_DEGREE] {
    debug_assert_eq!(v.len(), r.len());
    let mut elems = [F::ZERO; PACKING_DEGREE];
    elems[0] = F::ONE; // 1 ⊗ 1

    let mut horiz = [F::ZERO; PACKING_DEGREE];
    for (&vj, &rj) in v.iter().zip(r) {
        // In char 2: (1 + v) ⊗ (1 + r) + v ⊗ r = 1 ⊗ (1 + r) + v ⊗ 1.
        horiz.copy_from_slice(&elems);
        transpose_128x128(&mut horiz);
        F::scale_slice_inplace(&mut horiz, vj);
        transpose_128x128(&mut horiz);

        let one_plus_r = F::ONE + rj;
        F::scale_slice_inplace(&mut elems, one_plus_r);
        for (dst, &h) in elems.iter_mut().zip(&horiz) {
            *dst += h;
        }
    }
    elems
}

/// Fast in-place 128×128 `F_2` bit-matrix transpose on 128 `Poly128` elements using SWAR 8×8
/// bit-block transposes (16×16 blocks of 8×8 bits).
///
/// Output satisfies: `bit_a(elems'[b]) == bit_b(elems[a])`.
pub(crate) fn transpose_128x128(elems: &mut [F; PACKING_DEGREE]) {
    #[inline(always)]
    fn transpose_8x8(mut x: u64) -> u64 {
        let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
        x ^= t ^ (t << 7);
        t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
        x ^= t ^ (t << 14);
        t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
        x ^= t ^ (t << 28);
        x
    }

    let mut src_bytes = [[0u8; 16]; PACKING_DEGREE];
    for (row, &e) in elems.iter().enumerate() {
        src_bytes[row] = e.to_le_bytes();
    }
    let mut dst_bytes = [[0u8; 16]; PACKING_DEGREE];
    for br in 0..16 {
        let r0 = br * 8;
        let rows = &src_bytes[r0..r0 + 8];
        #[allow(clippy::needless_range_loop)]
        for bc in 0..16 {
            let block = u64::from_le_bytes([
                rows[0][bc],
                rows[1][bc],
                rows[2][bc],
                rows[3][bc],
                rows[4][bc],
                rows[5][bc],
                rows[6][bc],
                rows[7][bc],
            ]);
            let tb = transpose_8x8(block).to_le_bytes();
            let c0 = bc * 8;
            for (dst_row, &byte) in dst_bytes[c0..c0 + 8].iter_mut().zip(&tb) {
                dst_row[br] = byte;
            }
        }
    }
    for (row, bytes) in dst_bytes.iter().enumerate() {
        elems[row] = F::from_le_bytes(*bytes);
    }
}

/// Bit-slice fold computing `s_a^{(iota)} = sum_w eq_tables[iota][w] * bit_a(packed[w])`
/// for all `a in 0..128` and all `iota in 0..p` in a single parallel pass over `packed`.
///
/// Uses AVX-512 masked 512-bit XORs (`_mm512_mask_xor_epi64`) over L1-resident 512-element
/// sub-blocks (16 ZMM accumulators per 64-bit half, zero SWAR transpose / LUT overhead), with a
/// portable Method-of-Four-Russians fallback on non-AVX-512 targets.
fn fold_bit_slices_m4r(packed: &[F], eq_tables: &[&[F]]) -> Vec<[F; PACKING_DEGREE]> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if packed.len() >= 8 {
        return fold_bit_slices_avx512(packed, eq_tables);
    }

    fold_bit_slices_m4r_scalar(packed, eq_tables)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
fn fold_bit_slices_avx512(packed: &[F], eq_tables: &[&[F]]) -> Vec<[F; PACKING_DEGREE]> {
    use core::arch::x86_64::*;

    const NIB_TO_MASK8: [u8; 16] = [
        0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC,
        0xFF,
    ];

    let p = eq_tables.len();
    let n = packed.len();
    let chunk_elems = 4096usize.min(n).max(8);
    let num_chunks = n / chunk_elems;

    let fold_chunk = |cid: usize| -> Vec<[F; PACKING_DEGREE]> {
        let start = cid * chunk_elems;
        let end = start + chunk_elems;
        let mut out = vec![[F::ZERO; PACKING_DEGREE]; p];

        unsafe {
            let mut sub = start;
            while sub < end {
                let sub_end = (sub + 512).min(end);
                for iota in 0..p {
                    let eq = eq_tables[iota];
                    let acc_ptr = out[iota].as_mut_ptr();

                    // Low 64 bits (`a in 0..64` -> 16 ZMM accumulators, 4 Poly128 per ZMM).
                    let mut a0 = _mm512_loadu_si512(acc_ptr.add(0).cast());
                    let mut a1 = _mm512_loadu_si512(acc_ptr.add(4).cast());
                    let mut a2 = _mm512_loadu_si512(acc_ptr.add(8).cast());
                    let mut a3 = _mm512_loadu_si512(acc_ptr.add(12).cast());
                    let mut a4 = _mm512_loadu_si512(acc_ptr.add(16).cast());
                    let mut a5 = _mm512_loadu_si512(acc_ptr.add(20).cast());
                    let mut a6 = _mm512_loadu_si512(acc_ptr.add(24).cast());
                    let mut a7 = _mm512_loadu_si512(acc_ptr.add(28).cast());
                    let mut a8 = _mm512_loadu_si512(acc_ptr.add(32).cast());
                    let mut a9 = _mm512_loadu_si512(acc_ptr.add(36).cast());
                    let mut a10 = _mm512_loadu_si512(acc_ptr.add(40).cast());
                    let mut a11 = _mm512_loadu_si512(acc_ptr.add(44).cast());
                    let mut a12 = _mm512_loadu_si512(acc_ptr.add(48).cast());
                    let mut a13 = _mm512_loadu_si512(acc_ptr.add(52).cast());
                    let mut a14 = _mm512_loadu_si512(acc_ptr.add(56).cast());
                    let mut a15 = _mm512_loadu_si512(acc_ptr.add(60).cast());

                    for w in sub..sub_end {
                        let lo = (*packed.get_unchecked(w)).lo();
                        if lo == 0 {
                            continue;
                        }
                        let v = _mm512_broadcast_i32x4(core::mem::transmute::<u128, __m128i>(
                            (*eq.get_unchecked(w)).to_repr(),
                        ));
                        a0 = _mm512_mask_xor_epi64(
                            a0,
                            *NIB_TO_MASK8.get_unchecked((lo & 0xF) as usize),
                            a0,
                            v,
                        );
                        a1 = _mm512_mask_xor_epi64(
                            a1,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 4) & 0xF) as usize),
                            a1,
                            v,
                        );
                        a2 = _mm512_mask_xor_epi64(
                            a2,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 8) & 0xF) as usize),
                            a2,
                            v,
                        );
                        a3 = _mm512_mask_xor_epi64(
                            a3,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 12) & 0xF) as usize),
                            a3,
                            v,
                        );
                        a4 = _mm512_mask_xor_epi64(
                            a4,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 16) & 0xF) as usize),
                            a4,
                            v,
                        );
                        a5 = _mm512_mask_xor_epi64(
                            a5,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 20) & 0xF) as usize),
                            a5,
                            v,
                        );
                        a6 = _mm512_mask_xor_epi64(
                            a6,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 24) & 0xF) as usize),
                            a6,
                            v,
                        );
                        a7 = _mm512_mask_xor_epi64(
                            a7,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 28) & 0xF) as usize),
                            a7,
                            v,
                        );
                        a8 = _mm512_mask_xor_epi64(
                            a8,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 32) & 0xF) as usize),
                            a8,
                            v,
                        );
                        a9 = _mm512_mask_xor_epi64(
                            a9,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 36) & 0xF) as usize),
                            a9,
                            v,
                        );
                        a10 = _mm512_mask_xor_epi64(
                            a10,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 40) & 0xF) as usize),
                            a10,
                            v,
                        );
                        a11 = _mm512_mask_xor_epi64(
                            a11,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 44) & 0xF) as usize),
                            a11,
                            v,
                        );
                        a12 = _mm512_mask_xor_epi64(
                            a12,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 48) & 0xF) as usize),
                            a12,
                            v,
                        );
                        a13 = _mm512_mask_xor_epi64(
                            a13,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 52) & 0xF) as usize),
                            a13,
                            v,
                        );
                        a14 = _mm512_mask_xor_epi64(
                            a14,
                            *NIB_TO_MASK8.get_unchecked(((lo >> 56) & 0xF) as usize),
                            a14,
                            v,
                        );
                        a15 = _mm512_mask_xor_epi64(
                            a15,
                            *NIB_TO_MASK8.get_unchecked((lo >> 60) as usize),
                            a15,
                            v,
                        );
                    }

                    _mm512_storeu_si512(acc_ptr.add(0).cast(), a0);
                    _mm512_storeu_si512(acc_ptr.add(4).cast(), a1);
                    _mm512_storeu_si512(acc_ptr.add(8).cast(), a2);
                    _mm512_storeu_si512(acc_ptr.add(12).cast(), a3);
                    _mm512_storeu_si512(acc_ptr.add(16).cast(), a4);
                    _mm512_storeu_si512(acc_ptr.add(20).cast(), a5);
                    _mm512_storeu_si512(acc_ptr.add(24).cast(), a6);
                    _mm512_storeu_si512(acc_ptr.add(28).cast(), a7);
                    _mm512_storeu_si512(acc_ptr.add(32).cast(), a8);
                    _mm512_storeu_si512(acc_ptr.add(36).cast(), a9);
                    _mm512_storeu_si512(acc_ptr.add(40).cast(), a10);
                    _mm512_storeu_si512(acc_ptr.add(44).cast(), a11);
                    _mm512_storeu_si512(acc_ptr.add(48).cast(), a12);
                    _mm512_storeu_si512(acc_ptr.add(52).cast(), a13);
                    _mm512_storeu_si512(acc_ptr.add(56).cast(), a14);
                    _mm512_storeu_si512(acc_ptr.add(60).cast(), a15);

                    // High 64 bits (`a in 64..128` -> 16 ZMM accumulators).
                    let mut b0 = _mm512_loadu_si512(acc_ptr.add(64).cast());
                    let mut b1 = _mm512_loadu_si512(acc_ptr.add(68).cast());
                    let mut b2 = _mm512_loadu_si512(acc_ptr.add(72).cast());
                    let mut b3 = _mm512_loadu_si512(acc_ptr.add(76).cast());
                    let mut b4 = _mm512_loadu_si512(acc_ptr.add(80).cast());
                    let mut b5 = _mm512_loadu_si512(acc_ptr.add(84).cast());
                    let mut b6 = _mm512_loadu_si512(acc_ptr.add(88).cast());
                    let mut b7 = _mm512_loadu_si512(acc_ptr.add(92).cast());
                    let mut b8 = _mm512_loadu_si512(acc_ptr.add(96).cast());
                    let mut b9 = _mm512_loadu_si512(acc_ptr.add(100).cast());
                    let mut b10 = _mm512_loadu_si512(acc_ptr.add(104).cast());
                    let mut b11 = _mm512_loadu_si512(acc_ptr.add(108).cast());
                    let mut b12 = _mm512_loadu_si512(acc_ptr.add(112).cast());
                    let mut b13 = _mm512_loadu_si512(acc_ptr.add(116).cast());
                    let mut b14 = _mm512_loadu_si512(acc_ptr.add(120).cast());
                    let mut b15 = _mm512_loadu_si512(acc_ptr.add(124).cast());

                    for w in sub..sub_end {
                        let hi = (*packed.get_unchecked(w)).hi();
                        if hi == 0 {
                            continue;
                        }
                        let v = _mm512_broadcast_i32x4(core::mem::transmute::<u128, __m128i>(
                            (*eq.get_unchecked(w)).to_repr(),
                        ));
                        b0 = _mm512_mask_xor_epi64(
                            b0,
                            *NIB_TO_MASK8.get_unchecked((hi & 0xF) as usize),
                            b0,
                            v,
                        );
                        b1 = _mm512_mask_xor_epi64(
                            b1,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 4) & 0xF) as usize),
                            b1,
                            v,
                        );
                        b2 = _mm512_mask_xor_epi64(
                            b2,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 8) & 0xF) as usize),
                            b2,
                            v,
                        );
                        b3 = _mm512_mask_xor_epi64(
                            b3,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 12) & 0xF) as usize),
                            b3,
                            v,
                        );
                        b4 = _mm512_mask_xor_epi64(
                            b4,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 16) & 0xF) as usize),
                            b4,
                            v,
                        );
                        b5 = _mm512_mask_xor_epi64(
                            b5,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 20) & 0xF) as usize),
                            b5,
                            v,
                        );
                        b6 = _mm512_mask_xor_epi64(
                            b6,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 24) & 0xF) as usize),
                            b6,
                            v,
                        );
                        b7 = _mm512_mask_xor_epi64(
                            b7,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 28) & 0xF) as usize),
                            b7,
                            v,
                        );
                        b8 = _mm512_mask_xor_epi64(
                            b8,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 32) & 0xF) as usize),
                            b8,
                            v,
                        );
                        b9 = _mm512_mask_xor_epi64(
                            b9,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 36) & 0xF) as usize),
                            b9,
                            v,
                        );
                        b10 = _mm512_mask_xor_epi64(
                            b10,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 40) & 0xF) as usize),
                            b10,
                            v,
                        );
                        b11 = _mm512_mask_xor_epi64(
                            b11,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 44) & 0xF) as usize),
                            b11,
                            v,
                        );
                        b12 = _mm512_mask_xor_epi64(
                            b12,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 48) & 0xF) as usize),
                            b12,
                            v,
                        );
                        b13 = _mm512_mask_xor_epi64(
                            b13,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 52) & 0xF) as usize),
                            b13,
                            v,
                        );
                        b14 = _mm512_mask_xor_epi64(
                            b14,
                            *NIB_TO_MASK8.get_unchecked(((hi >> 56) & 0xF) as usize),
                            b14,
                            v,
                        );
                        b15 = _mm512_mask_xor_epi64(
                            b15,
                            *NIB_TO_MASK8.get_unchecked((hi >> 60) as usize),
                            b15,
                            v,
                        );
                    }

                    _mm512_storeu_si512(acc_ptr.add(64).cast(), b0);
                    _mm512_storeu_si512(acc_ptr.add(68).cast(), b1);
                    _mm512_storeu_si512(acc_ptr.add(72).cast(), b2);
                    _mm512_storeu_si512(acc_ptr.add(76).cast(), b3);
                    _mm512_storeu_si512(acc_ptr.add(80).cast(), b4);
                    _mm512_storeu_si512(acc_ptr.add(84).cast(), b5);
                    _mm512_storeu_si512(acc_ptr.add(88).cast(), b6);
                    _mm512_storeu_si512(acc_ptr.add(92).cast(), b7);
                    _mm512_storeu_si512(acc_ptr.add(96).cast(), b8);
                    _mm512_storeu_si512(acc_ptr.add(100).cast(), b9);
                    _mm512_storeu_si512(acc_ptr.add(104).cast(), b10);
                    _mm512_storeu_si512(acc_ptr.add(108).cast(), b11);
                    _mm512_storeu_si512(acc_ptr.add(112).cast(), b12);
                    _mm512_storeu_si512(acc_ptr.add(116).cast(), b13);
                    _mm512_storeu_si512(acc_ptr.add(120).cast(), b14);
                    _mm512_storeu_si512(acc_ptr.add(124).cast(), b15);
                }
                sub = sub_end;
            }
        }
        out
    };

    let merge = |mut left: Vec<[F; PACKING_DEGREE]>, right: Vec<[F; PACKING_DEGREE]>| {
        for (l, r) in left.iter_mut().zip(&right) {
            for (a, &b) in l.iter_mut().zip(r) {
                *a += b;
            }
        }
        left
    };

    #[cfg(feature = "parallel")]
    if n >= 16384 {
        return (0..num_chunks)
            .into_par_iter()
            .map(fold_chunk)
            .reduce(|| vec![[F::ZERO; PACKING_DEGREE]; p], merge);
    }
    (0..num_chunks)
        .map(fold_chunk)
        .fold(vec![[F::ZERO; PACKING_DEGREE]; p], merge)
}

#[allow(dead_code)]
fn fold_bit_slices_m4r_scalar(packed: &[F], eq_tables: &[&[F]]) -> Vec<[F; PACKING_DEGREE]> {
    let p = eq_tables.len();
    let n = packed.len();

    #[inline(always)]
    fn transpose_8x8(mut x: u64) -> u64 {
        let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
        x ^= t ^ (t << 7);
        t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
        x ^= t ^ (t << 14);
        t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
        x ^= t ^ (t << 28);
        x
    }

    #[inline(always)]
    fn build_lut4(v: &[F; 4]) -> [F; 16] {
        let mut t = [F::ZERO; 16];
        t[1] = v[0];
        t[2] = v[1];
        t[3] = v[0] + v[1];
        t[4] = v[2];
        t[5] = t[1] + v[2];
        t[6] = t[2] + v[2];
        t[7] = t[3] + v[2];
        t[8] = v[3];
        t[9] = t[1] + v[3];
        t[10] = t[2] + v[3];
        t[11] = t[3] + v[3];
        t[12] = t[4] + v[3];
        t[13] = t[5] + v[3];
        t[14] = t[6] + v[3];
        t[15] = t[7] + v[3];
        t
    }

    if n < 8 {
        let mut out = vec![[F::ZERO; PACKING_DEGREE]; p];
        for (w, &elem) in packed.iter().enumerate() {
            let mut bits = elem.to_repr();
            while bits != 0 {
                let a = bits.trailing_zeros() as usize;
                for iota in 0..p {
                    out[iota][a] += eq_tables[iota][w];
                }
                bits &= bits - 1;
            }
        }
        return out;
    }

    let chunk_elems = 1024usize.min(n).max(8);
    let num_chunks = n / chunk_elems;

    let fold_chunk = |cid: usize| -> Vec<[F; PACKING_DEGREE]> {
        let start = cid * chunk_elems;
        let end = start + chunk_elems;
        let mut acc = vec![[F::ZERO; PACKING_DEGREE]; p];
        let mut luts_lo = vec![[F::ZERO; 16]; p];
        let mut luts_hi = vec![[F::ZERO; 16]; p];

        let mut w = start;
        while w < end {
            let mut raw_bytes = [[0u8; 16]; 8];
            for k in 0..8 {
                raw_bytes[k] = packed[w + k].to_le_bytes();
            }
            for iota in 0..p {
                let eq = eq_tables[iota];
                luts_lo[iota] = build_lut4(&[eq[w], eq[w + 1], eq[w + 2], eq[w + 3]]);
                luts_hi[iota] = build_lut4(&[eq[w + 4], eq[w + 5], eq[w + 6], eq[w + 7]]);
            }
            // Transpose each of the 16 byte-columns of 8 elements into 8 bit-masks of 8 bits.
            #[allow(clippy::needless_range_loop)]
            for byte_idx in 0..16 {
                let blk = u64::from_le_bytes([
                    raw_bytes[0][byte_idx],
                    raw_bytes[1][byte_idx],
                    raw_bytes[2][byte_idx],
                    raw_bytes[3][byte_idx],
                    raw_bytes[4][byte_idx],
                    raw_bytes[5][byte_idx],
                    raw_bytes[6][byte_idx],
                    raw_bytes[7][byte_idx],
                ]);
                let masks = transpose_8x8(blk).to_le_bytes();
                let bit_base = byte_idx * 8;
                for (bit_off, &mask) in masks.iter().enumerate() {
                    if mask == 0 {
                        continue;
                    }
                    let lo = (mask & 0x0F) as usize;
                    let hi = (mask >> 4) as usize;
                    let a = bit_base + bit_off;
                    for iota in 0..p {
                        acc[iota][a] += luts_lo[iota][lo] + luts_hi[iota][hi];
                    }
                }
            }
            w += 8;
        }
        acc
    };

    let merge = |mut left: Vec<[F; PACKING_DEGREE]>, right: Vec<[F; PACKING_DEGREE]>| {
        for (l, r) in left.iter_mut().zip(&right) {
            for (a, &b) in l.iter_mut().zip(r) {
                *a += b;
            }
        }
        left
    };

    #[cfg(feature = "parallel")]
    if n >= 16384 {
        return (0..num_chunks)
            .into_par_iter()
            .map(fold_chunk)
            .reduce(|| vec![[F::ZERO; PACKING_DEGREE]; p], merge);
    }
    (0..num_chunks)
        .map(fold_chunk)
        .fold(vec![[F::ZERO; PACKING_DEGREE]; p], merge)
}

/// Build `A[w] = sum_iota gamma[iota] * sum_{b=0..128} eq_xi[b] * bit_b(eq_tables[iota][w])`.
///
/// Uses AVX-512 + GFNI (`VGF2P8AFFINEQB`) + VBMI (`VPERMI2B`) to evaluate each 128×128
/// `F_2`-linear map across 8 elements at once directly in ZMM registers (zero L1/L2 gather tables),
/// with a portable 16-byte LUT fallback on non-GFNI targets.
fn build_combined_a_table(eq_tables: &[&[F]], eq_xi: &[F], gammas: &[F]) -> Vec<F> {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "gfni"
    ))]
    if eq_tables[0].len() >= 8 {
        return build_combined_a_table_gfni(eq_tables, eq_xi, gammas);
    }

    build_combined_a_table_lut(eq_tables, eq_xi, gammas)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "gfni"
))]
fn build_combined_a_table_gfni(eq_tables: &[&[F]], eq_xi: &[F], gammas: &[F]) -> Vec<F> {
    use core::arch::x86_64::*;

    let n = eq_tables[0].len();
    let p = eq_tables.len();
    debug_assert!(n >= 8 && n.is_multiple_of(8));

    // Precompute per-claim 16×16 blocks of 8×8 bit-matrices in GFNI `VGF2P8AFFINEQB` format.
    // For input byte `c` and output byte `r`, `mat_qw[r][c]` stores 8 row bytes where byte `7 - i`
    // holds the mask of input bits `j in 0..8` contributing to output bit `i`.
    type GfniBitMatPair = ([[u64; 8]; 16], [[u64; 8]; 16]);
    let mats: Vec<GfniBitMatPair> = gammas
        .iter()
        .map(|&g| {
            let mut cols = [[0u8; 16]; PACKING_DEGREE];
            for (b, slot) in cols.iter_mut().enumerate() {
                *slot = (g * eq_xi[b]).to_le_bytes();
            }
            let mut m_lo = [[0u64; 8]; 16];
            let mut m_hi = [[0u64; 8]; 16];
            for c in 0..16 {
                for r in 0..16 {
                    let mut qw = 0u64;
                    for out_bit in 0..8 {
                        let mut row = 0u8;
                        for in_bit in 0..8 {
                            if ((cols[c * 8 + in_bit][r] >> out_bit) & 1) != 0 {
                                row |= 1u8 << in_bit;
                            }
                        }
                        qw |= u64::from(row) << (8 * (7 - out_bit));
                    }
                    if r < 8 {
                        m_lo[c][r] = qw;
                    } else {
                        m_hi[c][r - 8] = qw;
                    }
                }
            }
            (m_lo, m_hi)
        })
        .collect();

    // Byte permutation indices for transposing 8 Poly128 elements (2 ZMMs) <-> 16 u64 byte-planes.
    let mut perm_tr_lo_arr = [0u8; 64];
    let mut perm_tr_hi_arr = [0u8; 64];
    let mut perm_un_0_arr = [0u8; 64];
    let mut perm_un_1_arr = [0u8; 64];
    for c in 0..8 {
        for e in 0..8 {
            perm_tr_lo_arr[8 * c + e] = (16 * e + c) as u8;
            perm_tr_hi_arr[8 * c + e] = (16 * e + 8 + c) as u8;
        }
    }
    for e in 0..4 {
        for r in 0..16 {
            perm_un_0_arr[16 * e + r] = (8 * r + e) as u8;
            perm_un_1_arr[16 * e + r] = (8 * r + 4 + e) as u8;
        }
    }

    let mut out_uninit = huge_uninit_vec::<F>(n);
    let chunk = n.min(4096);

    let fill_chunk = |(cid, dst): (usize, &mut [core::mem::MaybeUninit<F>])| {
        let base = cid * chunk;
        let len = dst.len();
        debug_assert!(len.is_multiple_of(8));
        unsafe {
            let perm_tr_lo = _mm512_loadu_si512(perm_tr_lo_arr.as_ptr().cast());
            let perm_tr_hi = _mm512_loadu_si512(perm_tr_hi_arr.as_ptr().cast());
            let perm_un_0 = _mm512_loadu_si512(perm_un_0_arr.as_ptr().cast());
            let perm_un_1 = _mm512_loadu_si512(perm_un_1_arr.as_ptr().cast());
            let bcast = [
                _mm512_set1_epi64(0),
                _mm512_set1_epi64(1),
                _mm512_set1_epi64(2),
                _mm512_set1_epi64(3),
                _mm512_set1_epi64(4),
                _mm512_set1_epi64(5),
                _mm512_set1_epi64(6),
                _mm512_set1_epi64(7),
            ];

            // Preload per-claim ZMM matrix rows onto this thread's stack (2 KiB per claim).
            let mut z_mats: Vec<([__m512i; 16], [__m512i; 16])> = Vec::with_capacity(p);
            for (m_lo, m_hi) in &mats {
                let mut zlo = [_mm512_setzero_si512(); 16];
                let mut zhi = [_mm512_setzero_si512(); 16];
                for c in 0..16 {
                    zlo[c] = _mm512_loadu_si512(m_lo[c].as_ptr().cast());
                    zhi[c] = _mm512_loadu_si512(m_hi[c].as_ptr().cast());
                }
                z_mats.push((zlo, zhi));
            }

            let dst_ptr = dst.as_mut_ptr().cast::<F>();
            let mut off = 0usize;
            while off < len {
                let w = base + off;
                let mut acc_lo = _mm512_setzero_si512();
                let mut acc_hi = _mm512_setzero_si512();
                for (eq_tbl, (zlo, zhi)) in eq_tables.iter().zip(z_mats.iter()) {
                    let src_ptr = eq_tbl.as_ptr().add(w);
                    let z0 = _mm512_loadu_si512(src_ptr.cast());
                    let z1 = _mm512_loadu_si512(src_ptr.add(4).cast());
                    let in_lo = _mm512_permutex2var_epi8(z0, perm_tr_lo, z1);
                    let in_hi = _mm512_permutex2var_epi8(z0, perm_tr_hi, z1);

                    for c in 0..8 {
                        let x = _mm512_permutexvar_epi64(bcast[c], in_lo);
                        acc_lo =
                            _mm512_xor_si512(acc_lo, _mm512_gf2p8affine_epi64_epi8::<0>(x, zlo[c]));
                        acc_hi =
                            _mm512_xor_si512(acc_hi, _mm512_gf2p8affine_epi64_epi8::<0>(x, zhi[c]));
                    }
                    for c in 0..8 {
                        let x = _mm512_permutexvar_epi64(bcast[c], in_hi);
                        acc_lo = _mm512_xor_si512(
                            acc_lo,
                            _mm512_gf2p8affine_epi64_epi8::<0>(x, zlo[8 + c]),
                        );
                        acc_hi = _mm512_xor_si512(
                            acc_hi,
                            _mm512_gf2p8affine_epi64_epi8::<0>(x, zhi[8 + c]),
                        );
                    }
                }
                let out0 = _mm512_permutex2var_epi8(acc_lo, perm_un_0, acc_hi);
                let out1 = _mm512_permutex2var_epi8(acc_lo, perm_un_1, acc_hi);
                _mm512_storeu_si512(dst_ptr.add(off).cast(), out0);
                _mm512_storeu_si512(dst_ptr.add(off + 4).cast(), out1);
                off += 8;
            }
        }
    };

    if n >= 16384 {
        out_uninit
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(fill_chunk);
    } else {
        out_uninit
            .chunks_mut(chunk)
            .enumerate()
            .for_each(fill_chunk);
    }
    unsafe { assume_init_vec(out_uninit) }
}

#[allow(dead_code)]
fn build_combined_a_table_lut(eq_tables: &[&[F]], eq_xi: &[F], gammas: &[F]) -> Vec<F> {
    let n = eq_tables[0].len();
    let p = eq_tables.len();

    // Build per-claim `16 × 256` byte lookup tables folding `gamma[iota]` directly into `eq_xi`.
    let luts: Vec<Box<[[F; 256]; 16]>> = gammas
        .iter()
        .map(|&g| {
            let mut lut = vec![[F::ZERO; 256]; 16];
            for (byte_idx, table) in lut.iter_mut().enumerate() {
                let mut basis = [F::ZERO; 8];
                for (bit, slot) in basis.iter_mut().enumerate() {
                    *slot = g * eq_xi[byte_idx * 8 + bit];
                }
                for mask in 1usize..256 {
                    let lsb = mask.trailing_zeros() as usize;
                    table[mask] = table[mask ^ (1 << lsb)] + basis[lsb];
                }
            }
            let boxed: Box<[[F; 256]; 16]> = lut.into_boxed_slice().try_into().unwrap();
            boxed
        })
        .collect();

    #[inline(always)]
    fn apply_lut(val: F, lut: &[[F; 256]; 16]) -> F {
        let b = val.to_le_bytes();
        let s0 = (lut[0][b[0] as usize] + lut[1][b[1] as usize])
            + (lut[2][b[2] as usize] + lut[3][b[3] as usize]);
        let s1 = (lut[4][b[4] as usize] + lut[5][b[5] as usize])
            + (lut[6][b[6] as usize] + lut[7][b[7] as usize]);
        let s2 = (lut[8][b[8] as usize] + lut[9][b[9] as usize])
            + (lut[10][b[10] as usize] + lut[11][b[11] as usize]);
        let s3 = (lut[12][b[12] as usize] + lut[13][b[13] as usize])
            + (lut[14][b[14] as usize] + lut[15][b[15] as usize]);
        (s0 + s1) + (s2 + s3)
    }

    let mut out_uninit = huge_uninit_vec::<F>(n);
    let chunk = n.min(4096);
    let fill_chunk = |(cid, dst): (usize, &mut [core::mem::MaybeUninit<F>])| {
        let base = cid * chunk;
        for (off, slot) in dst.iter_mut().enumerate() {
            let w = base + off;
            let mut acc = apply_lut(eq_tables[0][w], &luts[0]);
            for iota in 1..p {
                acc += apply_lut(eq_tables[iota][w], &luts[iota]);
            }
            slot.write(acc);
        }
    };

    if n >= 16384 {
        out_uninit
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(fill_chunk);
    } else {
        out_uninit
            .chunks_mut(chunk)
            .enumerate()
            .for_each(fill_chunk);
    }
    unsafe { assume_init_vec(out_uninit) }
}

fn quad_sumcheck_measure(a: &[F], g: &[F]) -> [F; 2] {
    let n = a.len();
    debug_assert_eq!(n, g.len());
    debug_assert!(n >= 2 && n.is_multiple_of(2));

    let measure_slice = |(sa, sg): (&[F], &[F])| -> [F; 2] {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if sa.len() >= 8 {
            use core::arch::x86_64::*;

            use crate::algebra::fields::poly128::avx512::{Acc128x4, load_128x4};
            unsafe {
                let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
                let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
                let mut acc0 = Acc128x4::zero();
                let mut acc2 = Acc128x4::zero();
                let mut i = 0;
                while i + 8 <= sa.len() {
                    let a_z0 = load_128x4(sa.as_ptr().add(i));
                    let a_z1 = load_128x4(sa.as_ptr().add(i + 4));
                    let g_z0 = load_128x4(sg.as_ptr().add(i));
                    let g_z1 = load_128x4(sg.as_ptr().add(i + 4));
                    let a0 = _mm512_permutex2var_epi64(a_z0, idx_even, a_z1);
                    let a1 = _mm512_permutex2var_epi64(a_z0, idx_odd, a_z1);
                    let g0 = _mm512_permutex2var_epi64(g_z0, idx_even, g_z1);
                    let g1 = _mm512_permutex2var_epi64(g_z0, idx_odd, g_z1);
                    acc0.mac(a0, g0);
                    acc2.mac(_mm512_xor_si512(a0, a1), _mm512_xor_si512(g0, g1));
                    i += 8;
                }
                let mut c0 = acc0.reduce_horizontal();
                let mut c2 = acc2.reduce_horizontal();
                while i < sa.len() {
                    c0 += sa[i] * sg[i];
                    c2 += (sa[i] + sa[i + 1]) * (sg[i] + sg[i + 1]);
                    i += 2;
                }
                return [c0, c2];
            }
        }
        let mut c0 = F::ZERO;
        let mut c2 = F::ZERO;
        for i in (0..sa.len()).step_by(2) {
            c0 += sa[i] * sg[i];
            c2 += (sa[i] + sa[i + 1]) * (sg[i] + sg[i + 1]);
        }
        [c0, c2]
    };

    #[cfg(feature = "parallel")]
    if n >= 32768 {
        return a
            .par_chunks(4096)
            .zip(g.par_chunks(4096))
            .map(measure_slice)
            .reduce(|| [F::ZERO; 2], |x, y| [x[0] + y[0], x[1] + y[1]]);
    }
    measure_slice((a, g))
}

/// Fuse folding `(a, g)` at challenge `r` into half-size `(next_a, next_g)` WITH measuring the
/// next quadratic sumcheck round `[c0, c2]` on `(next_a, next_g)` in a single memory pass.
fn quad_sumcheck_fold_and_measure(a: &[F], g: &[F], r: F) -> (Vec<F>, Vec<F>, [F; 2]) {
    let n = a.len();
    debug_assert_eq!(n, g.len());
    debug_assert!(n >= 4 && n.is_multiple_of(4));
    let half = n / 2;
    let mut next_a_u = huge_uninit_vec::<F>(half);
    let mut next_g_u = huge_uninit_vec::<F>(half);

    #[allow(clippy::type_complexity)]
    let process_chunk = |(dst_a, dst_g, src_a, src_g): (
        &mut [core::mem::MaybeUninit<F>],
        &mut [core::mem::MaybeUninit<F>],
        &[F],
        &[F],
    )|
     -> [F; 2] {
        let len = dst_a.len();
        debug_assert_eq!(dst_g.len(), len);
        debug_assert_eq!(src_a.len(), 2 * len);
        debug_assert_eq!(src_g.len(), 2 * len);
        debug_assert!(len.is_multiple_of(2));

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if len >= 8 {
            use core::arch::x86_64::*;

            use crate::algebra::fields::poly128::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4,
                store_128x4,
            };
            unsafe {
                let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
                let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
                let rv = broadcast_128x4(r);
                let rs = prep_sum_128x4(rv);
                let da = dst_a.as_mut_ptr().cast::<F>();
                let dg = dst_g.as_mut_ptr().cast::<F>();
                let sa = src_a.as_ptr();
                let sg = src_g.as_ptr();
                let mut acc0 = Acc128x4::zero();
                let mut acc2 = Acc128x4::zero();
                let mut i = 0usize;
                while i + 8 <= len {
                    // Fold 8 elements of `a` (`16 -> 8`) and deinterleave into `(na0, na1)`.
                    let az0 = load_128x4(sa.add(2 * i));
                    let az1 = load_128x4(sa.add(2 * i + 4));
                    let ae0 = _mm512_permutex2var_epi64(az0, idx_even, az1);
                    let ao0 = _mm512_permutex2var_epi64(az0, idx_odd, az1);
                    let af0 = _mm512_xor_si512(
                        ae0,
                        mul_128x4_prepped(_mm512_xor_si512(ae0, ao0), rv, rs),
                    );
                    store_128x4(da.add(i), af0);

                    let az2 = load_128x4(sa.add(2 * i + 8));
                    let az3 = load_128x4(sa.add(2 * i + 12));
                    let ae1 = _mm512_permutex2var_epi64(az2, idx_even, az3);
                    let ao1 = _mm512_permutex2var_epi64(az2, idx_odd, az3);
                    let af1 = _mm512_xor_si512(
                        ae1,
                        mul_128x4_prepped(_mm512_xor_si512(ae1, ao1), rv, rs),
                    );
                    store_128x4(da.add(i + 4), af1);

                    // Fold 8 elements of `g` (`16 -> 8`) and deinterleave into `(ng0, ng1)`.
                    let gz0 = load_128x4(sg.add(2 * i));
                    let gz1 = load_128x4(sg.add(2 * i + 4));
                    let ge0 = _mm512_permutex2var_epi64(gz0, idx_even, gz1);
                    let go0 = _mm512_permutex2var_epi64(gz0, idx_odd, gz1);
                    let gf0 = _mm512_xor_si512(
                        ge0,
                        mul_128x4_prepped(_mm512_xor_si512(ge0, go0), rv, rs),
                    );
                    store_128x4(dg.add(i), gf0);

                    let gz2 = load_128x4(sg.add(2 * i + 8));
                    let gz3 = load_128x4(sg.add(2 * i + 12));
                    let ge1 = _mm512_permutex2var_epi64(gz2, idx_even, gz3);
                    let go1 = _mm512_permutex2var_epi64(gz2, idx_odd, gz3);
                    let gf1 = _mm512_xor_si512(
                        ge1,
                        mul_128x4_prepped(_mm512_xor_si512(ge1, go1), rv, rs),
                    );
                    store_128x4(dg.add(i + 4), gf1);

                    // Accumulate next round's `(c0, c2)` while `(af0, af1, gf0, gf1)` are in ZMMs.
                    let na0 = _mm512_permutex2var_epi64(af0, idx_even, af1);
                    let na1 = _mm512_permutex2var_epi64(af0, idx_odd, af1);
                    let ng0 = _mm512_permutex2var_epi64(gf0, idx_even, gf1);
                    let ng1 = _mm512_permutex2var_epi64(gf0, idx_odd, gf1);
                    acc0.mac(na0, ng0);
                    acc2.mac(_mm512_xor_si512(na0, na1), _mm512_xor_si512(ng0, ng1));
                    i += 8;
                }
                let mut c0 = acc0.reduce_horizontal();
                let mut c2 = acc2.reduce_horizontal();
                while i < len {
                    let a0 = *sa.add(2 * i) + r * (*sa.add(2 * i) + *sa.add(2 * i + 1));
                    let a1 = *sa.add(2 * i + 2) + r * (*sa.add(2 * i + 2) + *sa.add(2 * i + 3));
                    let g0 = *sg.add(2 * i) + r * (*sg.add(2 * i) + *sg.add(2 * i + 1));
                    let g1 = *sg.add(2 * i + 2) + r * (*sg.add(2 * i + 2) + *sg.add(2 * i + 3));
                    *da.add(i) = a0;
                    *da.add(i + 1) = a1;
                    *dg.add(i) = g0;
                    *dg.add(i + 1) = g1;
                    c0 += a0 * g0;
                    c2 += (a0 + a1) * (g0 + g1);
                    i += 2;
                }
                return [c0, c2];
            }
        }

        let mut c0 = F::ZERO;
        let mut c2 = F::ZERO;
        for i in (0..len).step_by(2) {
            let a0 = src_a[2 * i] + r * (src_a[2 * i] + src_a[2 * i + 1]);
            let a1 = src_a[2 * i + 2] + r * (src_a[2 * i + 2] + src_a[2 * i + 3]);
            let g0 = src_g[2 * i] + r * (src_g[2 * i] + src_g[2 * i + 1]);
            let g1 = src_g[2 * i + 2] + r * (src_g[2 * i + 2] + src_g[2 * i + 3]);
            dst_a[i].write(a0);
            dst_a[i + 1].write(a1);
            dst_g[i].write(g0);
            dst_g[i + 1].write(g1);
            c0 += a0 * g0;
            c2 += (a0 + a1) * (g0 + g1);
        }
        [c0, c2]
    };

    #[cfg(feature = "parallel")]
    let msg = if half >= 16384 {
        next_a_u
            .par_chunks_mut(2048)
            .zip(next_g_u.par_chunks_mut(2048))
            .zip(a.par_chunks(4096))
            .zip(g.par_chunks(4096))
            .map(|(((da, dg), sa), sg)| process_chunk((da, dg, sa, sg)))
            .reduce(|| [F::ZERO; 2], |x, y| [x[0] + y[0], x[1] + y[1]])
    } else {
        process_chunk((&mut next_a_u, &mut next_g_u, a, g))
    };
    #[cfg(not(feature = "parallel"))]
    let msg = process_chunk((&mut next_a_u, &mut next_g_u, a, g));

    // SAFETY: Every slot of `next_a_u` and `next_g_u` was initialized above.
    unsafe { (assume_init_vec(next_a_u), assume_init_vec(next_g_u), msg) }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::{
        CastorPcs,
        algebra::multilinear::eq_index,
        castor::params::{JohnsonRadiusMode, ProximityBudget},
        hash::{Blake3Hash, Sha256Hash},
        protocols::rs_beep::{InnerSchedulePreset, RsBeepSchedule},
    };

    #[test]
    fn pack_unpack_and_transpose_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0x5253_0001);
        for mu in [7usize, 10, 14] {
            let bits: Vec<bool> = (0..1 << mu).map(|_| rng.random_bool(0.5)).collect();
            let packed = pack_bits_batch_major(&bits);
            assert_eq!(packed.len(), 1 << (mu - 7));
            assert_eq!(unpack_bits_batch_major(&packed), bits);
        }

        let mut mat = [F::ZERO; 128];
        for slot in &mut mat {
            *slot = F::random(&mut rng);
        }
        let orig = mat;
        transpose_128x128(&mut mat);
        for (a, orig_a) in orig.iter().enumerate() {
            for (b, mat_b) in mat.iter().enumerate() {
                let orig_ab = (orig_a.to_repr() >> b) & 1;
                let trans_ba = (mat_b.to_repr() >> a) & 1;
                assert_eq!(orig_ab, trans_ba);
            }
        }
        transpose_128x128(&mut mat);
        assert_eq!(mat, orig);
    }

    #[test]
    fn simd_ring_switch_kernels_match_scalar_reference() {
        let mut rng = StdRng::seed_from_u64(0x5253_513D);
        // Verify all 128 basis vectors + random values for both `fold_bit_slices` and `build_combined_a_table`.
        let mut packed: Vec<F> = (0..128).map(F::basis_power).collect();
        while packed.len() < 1024 {
            packed.push(F::random(&mut rng));
        }
        let eq0: Vec<F> = (0..1024)
            .map(|i| {
                if i < 128 {
                    F::basis_power(i)
                } else {
                    F::random(&mut rng)
                }
            })
            .collect();
        let eq1: Vec<F> = (0..1024).map(|_| F::random(&mut rng)).collect();
        let eq_refs = [eq0.as_slice(), eq1.as_slice()];

        let folded_simd = fold_bit_slices_m4r(&packed, &eq_refs);
        let folded_ref = fold_bit_slices_m4r_scalar(&packed, &eq_refs);
        assert_eq!(folded_simd, folded_ref, "fold_bit_slices SIMD mismatch");

        let eq_xi: Vec<F> = (0..128).map(|_| F::random(&mut rng)).collect();
        let gammas = [F::random(&mut rng), F::random(&mut rng)];
        let a_simd = build_combined_a_table(&eq_refs, &eq_xi, &gammas);
        let a_ref = build_combined_a_table_lut(&eq_refs, &eq_xi, &gammas);
        assert_eq!(a_simd, a_ref, "build_combined_a_table GFNI mismatch");
    }

    fn eval_prefix_weighted_direct(bits: &[bool], claim: &PrefixWeightedClaim) -> F {
        let m = claim.suffix_point.len();
        let n0 = 1usize << m;
        let eq_v = eq_table(&claim.suffix_point);
        let mut total = F::ZERO;
        for (w, &ew) in eq_v.iter().enumerate().take(n0) {
            let base = w * 128;
            for (a, &pw) in claim.prefix_weights.iter().enumerate() {
                if bits[base + a] {
                    total += pw * ew;
                }
            }
        }
        total
    }

    #[test]
    fn ring_switch_p1_and_p2_end_to_end_with_castor_pcs() {
        let mut rng = StdRng::seed_from_u64(0x5253_0002);
        let mu = 17usize; // N_0 = 2^10 packed elements
        let m = mu - 7;
        let bits: Vec<bool> = (0..1 << mu).map(|_| rng.random_bool(0.5)).collect();
        let packed = pack_bits_batch_major(&bits);

        let outer =
            ProximityBudget::derive(3, m - 3, 2, JohnsonRadiusMode::Endpoint, 100, None).unwrap();
        let params = outer.to_pcs_params(0).unwrap();
        let sched = RsBeepSchedule::from_preset(InnerSchedulePreset::Balanced, m, m - 3, 1, 100, 0)
            .unwrap();

        // Test p = 1 (standard MLE eval) with BLAKE3
        {
            let pcs = CastorPcs::<Blake3Hash>::setup(params, sched.clone(), &mut rng).unwrap();
            let (cm, data) = pcs.commit(packed.clone()).unwrap();
            let cm_bytes = cm.to_bytes();
            let (_, ell_0) = crate::derive_ood_points::<Blake3Hash>(
                &pcs.param_id(),
                &cm.root,
                params.num_outer_tags(),
                params.log_cols(),
            );

            let pt: Vec<F> = (0..mu).map(|_| F::random(&mut rng)).collect();
            let y: F = bits
                .iter()
                .enumerate()
                .filter(|&(_, &b)| b)
                .map(|(idx, _)| eq_index(&pt, idx))
                .sum();
            let claim = PrefixWeightedClaim::from_mle_point(&pt, y).unwrap();
            assert_eq!(eval_prefix_weighted_direct(&bits, &claim), y);

            let mut tr_p = Transcript::<Blake3Hash>::new(b"rs/p1");
            let (rs_proof, reduced) = ring_switch_prove(
                &packed,
                &pcs.param_id(),
                &cm_bytes,
                &ell_0,
                b"",
                std::slice::from_ref(&claim),
                &mut tr_p,
            )
            .unwrap();
            assert_eq!(rs_proof.size_bytes(), (127 + 2 * m + 1) * 16);
            assert_eq!(rs_proof.to_bytes().len(), rs_proof.size_bytes());

            let (y_pcs, pcs_proof, _) = pcs.eval(&data, &reduced.point, &mut tr_p).unwrap();
            assert_eq!(y_pcs, reduced.value);

            let mut tr_v = Transcript::<Blake3Hash>::new(b"rs/p1");
            let v_reduced = ring_switch_verify(
                &pcs.param_id(),
                &cm_bytes,
                &ell_0,
                b"",
                &[claim],
                &rs_proof,
                &mut tr_v,
            )
            .unwrap();
            assert_eq!(v_reduced, reduced);
            pcs.verify(
                &cm,
                &v_reduced.point,
                v_reduced.value,
                &pcs_proof,
                &mut tr_v,
            )
            .unwrap();
        }

        // Test p = 2 (Flock-style univariate-skip claims, including leading zero weights!) with SHA-256
        {
            let pcs = CastorPcs::<Sha256Hash>::setup(params, sched, &mut rng).unwrap();
            let (cm, data) = pcs.commit(packed.clone()).unwrap();
            let cm_bytes = cm.to_bytes();
            let (_, ell_0) = crate::derive_ood_points::<Sha256Hash>(
                &pcs.param_id(),
                &cm.root,
                params.num_outer_tags(),
                params.log_cols(),
            );

            let mut skip0 = [F::ZERO; 64];
            for s in &mut skip0[5..] {
                *s = F::random(&mut rng);
            }
            let x0_0 = F::random(&mut rng);
            let suf0: Vec<F> = (0..m).map(|_| F::random(&mut rng)).collect();
            let mut cl0 = PrefixWeightedClaim::from_skip_weights(&skip0, x0_0, suf0, F::ZERO);
            cl0.value = eval_prefix_weighted_direct(&bits, &cl0);

            let mut skip1 = [F::ZERO; 64];
            for s in &mut skip1 {
                *s = F::random(&mut rng);
            }
            // Force x_outer_0 = 1 so indices 0..64 are all zero and first nonzero is >= 64!
            let suf1: Vec<F> = (0..m).map(|_| F::random(&mut rng)).collect();
            let mut cl1 = PrefixWeightedClaim::from_skip_weights(&skip1, F::ONE, suf1, F::ZERO);
            cl1.value = eval_prefix_weighted_direct(&bits, &cl1);

            let claims = [cl0, cl1];
            let mut tr_p = Transcript::<Sha256Hash>::new(b"rs/p2-flock");
            let (rs_proof, reduced) = ring_switch_prove(
                &packed,
                &pcs.param_id(),
                &cm_bytes,
                &ell_0,
                b"flock-frontend-digest",
                &claims,
                &mut tr_p,
            )
            .unwrap();
            assert_eq!(rs_proof.size_bytes(), (2 * 127 + 2 * m + 1) * 16);

            let rs_digest_p = tr_p.chain_digest();
            let (y_pcs, pcs_proof, _) = pcs.eval(&data, &reduced.point, &mut tr_p).unwrap();
            assert_eq!(y_pcs, reduced.value);

            let mut tr_v = Transcript::<Sha256Hash>::new(b"rs/p2-flock");
            let v_reduced = ring_switch_verify(
                &pcs.param_id(),
                &cm_bytes,
                &ell_0,
                b"flock-frontend-digest",
                &claims,
                &rs_proof,
                &mut tr_v,
            )
            .unwrap();
            assert_eq!(v_reduced, reduced);
            assert_eq!(tr_v.chain_digest(), rs_digest_p);
            pcs.verify(
                &cm,
                &v_reduced.point,
                v_reduced.value,
                &pcs_proof,
                &mut tr_v,
            )
            .unwrap();

            // Tampering `packed_eval` must fail!
            let mut bad_eval_proof = rs_proof.clone();
            bad_eval_proof.packed_eval += F::ONE;
            let mut tr_bad_eval = Transcript::<Sha256Hash>::new(b"rs/p2-flock");
            assert!(
                ring_switch_verify(
                    &pcs.param_id(),
                    &cm_bytes,
                    &ell_0,
                    b"flock-frontend-digest",
                    &claims,
                    &bad_eval_proof,
                    &mut tr_bad_eval,
                )
                .is_err()
            );

            // Tampering any claim value must fail!
            let mut bad_claims = claims.clone();
            bad_claims[1].value += F::ONE;
            let mut tr_bad = Transcript::<Sha256Hash>::new(b"rs/p2-flock");
            assert!(
                ring_switch_verify(
                    &pcs.param_id(),
                    &cm_bytes,
                    &ell_0,
                    b"flock-frontend-digest",
                    &bad_claims,
                    &rs_proof,
                    &mut tr_bad,
                )
                .is_err()
            );
        }
    }
}
