//! Additive RS folding with packet Merkle commitments and split-eq quadratic sumcheck.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use core::any::TypeId;
use core::marker::PhantomData;

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{assume_init_vec, huge_uninit_vec, write_slice};
use crate::cantor_ntt::{
    combine_and_fold_rounds, combine_cosets_into, encode, fold_packet, fold_rounds_128,
};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::field::F4Poly128;
use crate::field::{BinaryField, EmbedInto};
use crate::merkle::{MerkleTree, verify, write_fields};
use crate::poly::{eq_points, eq_table};
use crate::sumcheck::{fold_slice_inplace, fold_slice_into, fold_slice_into_uninit};
use crate::{CastorError, ChallengeField as F, Digest, MultiOpening, Transcript};

/// Grouped FRI folding parameters. Queries count complete paths from the initial packets.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FriConfig {
    pub log_blowup: usize,
    pub fold_step: usize,
    pub queries: usize,
    pub cap_log: usize,
}

/// Error terms for the analyzed interactive backend, expressed in bits.
#[derive(Clone, Copy, Debug)]
pub struct FriBudget {
    pub path_sampling_bits: f64,
    pub folding_bits: f64,
    pub evaluation_bits: f64,
    pub total_bits: f64,
}

impl Default for FriConfig {
    fn default() -> Self {
        Self {
            log_blowup: 1,
            fold_step: 2,
            queries: 320,
            cap_log: 0,
        }
    }
}

impl FriConfig {
    pub(crate) fn check(self, log_cols: usize) -> Result<(), CastorError> {
        if log_cols == 0
            || !(1..=8).contains(&self.log_blowup)
            || !(1..=8).contains(&self.fold_step)
            || self.queries == 0
            || self.cap_log > 8
            || log_cols
                .checked_add(self.log_blowup)
                .is_none_or(|bits| bits >= usize::BITS as usize - 4)
        {
            return Err(CastorError::InvalidParameters(
                "invalid FRI geometry or query count",
            ));
        }
        Ok(())
    }

    pub fn budget(self, log_cols: usize) -> Result<FriBudget, CastorError> {
        self.check(log_cols)?;
        let initial_packets = 1 << (log_cols + self.log_blowup - self.fold_step.min(log_cols));
        let queries = self.initial_queries(log_cols);
        let sampling = if queries == initial_packets {
            0.0
        } else {
            0.8_f64.powf(queries as f64)
        };
        // With the fixed agreement threshold a=4/5 and relative RS distance
        // at least 1/2, the exact-set MCA slack is at least 3/250.
        let mut remaining = log_cols + self.log_blowup;
        let mut folding_numerator = 0.0;
        for arity in self.arities(log_cols) {
            remaining -= arity;
            let child_length = (1_usize << remaining) as f64;
            folding_numerator += arity as f64 * (0.285 * child_length + 24.0) / (3.0 / 250.0);
        }
        let inv_q = (-128.0_f64).exp2();
        let folding = folding_numerator * inv_q;
        let evaluation = 2.0 * log_cols as f64 * inv_q;
        Ok(FriBudget {
            path_sampling_bits: -sampling.log2(),
            folding_bits: -folding.log2(),
            evaluation_bits: -evaluation.log2(),
            total_bits: -(sampling + folding + evaluation).log2(),
        })
    }

    pub fn initial_queries(self, log_cols: usize) -> usize {
        self.queries
            .min(1 << (log_cols + self.log_blowup - self.fold_step.min(log_cols)))
    }

    fn arities(self, log_cols: usize) -> impl Iterator<Item = usize> {
        (0..log_cols)
            .step_by(self.fold_step)
            .map(move |used| self.fold_step.min(log_cols - used))
    }

    fn absorb(self, transcript: &mut Transcript) {
        let config = [self.log_blowup, self.fold_step, self.queries, self.cap_log];
        transcript.absorb(
            b"fri-geometry",
            &config.map(|v| v as u64).map(u64::to_le_bytes).concat(),
        );
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FriRound {
    pub root: Digest,
    pub packets: MultiOpening<F>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FriProof<M = F> {
    pub sumcheck: Vec<[F; 2]>,
    pub final_value: F,
    pub witness_packets: MultiOpening<F>,
    pub parameter_packets: MultiOpening<M>,
    pub layers: Vec<FriRound>,
}

impl<M: BinaryField> FriProof<M> {
    pub fn size_bytes(&self) -> usize {
        32 * self.sumcheck.len()
            + 16
            + self.witness_packets.values_bytes()
            + self.witness_packets.authentication_bytes()
            + self.parameter_packets.values_bytes()
            + self.parameter_packets.authentication_bytes()
            + self
                .layers
                .iter()
                .map(|round| {
                    32 + round.packets.values_bytes() + round.packets.authentication_bytes()
                })
                .sum::<usize>()
    }

    pub(crate) fn write_bytes(&self, out: &mut Vec<u8>) {
        write_fields(self.sumcheck.as_flattened(), out);
        for layer in &self.layers {
            out.extend_from_slice(&layer.root);
        }
        write_fields(&[self.final_value], out);
        self.witness_packets.write_bytes(out);
        self.parameter_packets.write_bytes(out);
        for layer in &self.layers {
            layer.packets.write_bytes(out);
        }
    }
}

pub(crate) struct Encoded<T = F> {
    values: Vec<T>,
    width: usize,
    tree: MerkleTree,
}

impl<T: BinaryField> Encoded<T> {
    fn new(values: Vec<T>, width: usize) -> Self {
        let tree = MerkleTree::new(&values, width);
        Self {
            values,
            width,
            tree,
        }
    }

    pub(crate) fn root(&self) -> Digest {
        self.tree.root()
    }

    fn open(&self, indices: &[usize], cap_log: usize) -> MultiOpening<T> {
        let num_leaves = self.values.len() / self.width;
        debug_assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.ilog2() as usize;
        self.tree
            .open(&self.values, self.width, indices, cap_log.min(log_leaves))
    }
}

pub(crate) struct FriBackend<M> {
    pub(crate) verifier: FriVerifier<M>,
    /// Coset-contiguous encoded parameters `[coset][param_idx][offset_in_coset]`.
    parameters: Encoded<M>,
}

#[derive(Clone, Copy)]
pub(crate) struct FriVerifier<M> {
    config: FriConfig,
    log_cols: usize,
    spectra_count: usize,
    pub(crate) root: Digest,
    field: PhantomData<M>,
}

impl<M: EmbedInto<F>> FriBackend<M> {
    pub(crate) fn setup(
        config: FriConfig,
        log_cols: usize,
        spectra: &[M],
    ) -> Result<Self, CastorError> {
        config.check(log_cols)?;
        if log_cols + config.log_blowup > M::BITS {
            return Err(CastorError::InvalidParameters(
                "FRI domain exceeds the multiplier field",
            ));
        }
        let k = 1usize << log_cols;
        let arity = config.fold_step.min(log_cols);
        let packet_size = 1usize << arity;
        let words: Vec<Vec<M>> = spectra
            .chunks_exact(k)
            .map(|table| encode(table, config.log_blowup))
            .collect();
        let count = words.len();
        let n = k << config.log_blowup;
        let leaf_width = count * packet_size;

        // Pack in coset-contiguous layout `[coset][param_idx][offset_in_coset]` so each coset's
        // `packet_size` elements per parameter are contiguous for zero-shuffle AVX-512 combining.
        let mut packed = huge_uninit_vec::<M>(n * count);
        packed
            .par_chunks_exact_mut(leaf_width)
            .with_min_len(256)
            .enumerate()
            .for_each(|(c, coset_dst)| {
                let src_off = c * packet_size;
                for (p, word) in words.iter().enumerate() {
                    let dst_off = p * packet_size;
                    write_slice(
                        &mut coset_dst[dst_off..dst_off + packet_size],
                        &word[src_off..src_off + packet_size],
                    );
                }
            });
        // SAFETY: Every coset slot in `packed` was written by `write_slice` above.
        let packed = unsafe { assume_init_vec(packed) };
        let parameters = Encoded::new(packed, leaf_width);
        Ok(Self {
            verifier: FriVerifier {
                config,
                log_cols,
                spectra_count: count,
                root: parameters.root(),
                field: PhantomData,
            },
            parameters,
        })
    }

    pub(crate) fn commit(&self, spectrum: &[F]) -> Encoded {
        let arity = self.verifier.config.fold_step.min(self.verifier.log_cols);
        Encoded::new(
            encode(spectrum, self.verifier.config.log_blowup),
            1 << arity,
        )
    }

    pub(crate) fn prove(
        &self,
        encoded: &Encoded,
        mut message: Vec<F>,
        spectra: &[M],
        point: &[F],
        beta: F,
        transcript: &mut Transcript,
    ) -> FriProof<M> {
        let powers = beta_powers(beta, self.verifier.spectra_count);
        // Single-pass AVX-512 deferred-reduction accumulation: `message += Σ powers[p] * spectra[p]`.
        accumulate_spectra(&mut message, spectra, &powers);

        // Split-eq quadratic sumcheck without allocating or folding `eq_table(point)`!
        // Lazily initialize ping-pong `scratch` on the first parallel fold (`half >= 4096`),
        // backed by `MADV_HUGEPAGE` with zero pre-memset.
        let mut scratch: Vec<F> = Vec::new();
        let mut msg_len = message.len();
        let mut in_msg = true;
        let mut eq_prefix = F::ONE;
        let mut messages = Vec::with_capacity(self.verifier.log_cols);
        let mut layers: Vec<Encoded> = Vec::new();
        let arities: Vec<_> = self
            .verifier
            .config
            .arities(self.verifier.log_cols)
            .collect();

        let mut axis = 0;
        for (layer, &arity) in arities.iter().enumerate() {
            let mut challenges = Vec::with_capacity(arity);
            for _ in 0..arity {
                let active: &[F] = if in_msg {
                    &message[..msg_len]
                } else {
                    &scratch[..msg_len]
                };
                let poly = split_eq_quadratic_message(active, &point[axis..], eq_prefix);
                let r = quadratic_challenge(poly, transcript);
                messages.push(poly);
                eq_prefix *= F::ONE + point[axis] + r;
                let half = msg_len / 2;
                if half >= 4096 {
                    if in_msg {
                        if scratch.is_empty() {
                            let mut uninit = huge_uninit_vec::<F>(half);
                            fold_slice_into_uninit(&message[..msg_len], &mut uninit, r);
                            // SAFETY: `fold_slice_into_uninit` initialized all `half` elements.
                            scratch = unsafe { assume_init_vec(uninit) };
                        } else {
                            fold_slice_into(&message[..msg_len], &mut scratch[..half], r);
                        }
                    } else {
                        fold_slice_into(&scratch[..msg_len], &mut message[..half], r);
                    }
                    in_msg = !in_msg;
                } else if in_msg {
                    fold_slice_inplace(&mut message[..msg_len], r);
                } else {
                    fold_slice_inplace(&mut scratch[..msg_len], r);
                }
                msg_len = half;
                axis += 1;
                challenges.push(r);
            }
            if let Some(&next) = arities.get(layer + 1) {
                let folded = if let Some(source) = layers.last() {
                    fold_rounds_128(&source.values, &challenges)
                } else {
                    combine_and_fold_rounds(
                        &encoded.values,
                        &self.parameters.values,
                        &powers,
                        &challenges,
                    )
                };
                let next_layer = Encoded::new(folded, 1 << next);
                transcript.absorb(b"fri-layer-root", &next_layer.root());
                layers.push(next_layer);
            }
        }
        let final_value = if in_msg { message[0] } else { scratch[0] };
        transcript.absorb_fields(b"fri-final", &[final_value]);

        let indices = self.verifier.queries(transcript);
        let witness_packets = encoded.open(&indices, self.verifier.config.cap_log);
        let parameter_packets = self.parameters.open(&indices, self.verifier.config.cap_log);
        let layers = layers
            .into_iter()
            .zip(arities.into_iter().skip(1))
            .scan(indices, |indices, (layer, next_arity)| {
                *indices = shifted(indices, next_arity);
                Some(FriRound {
                    root: layer.root(),
                    packets: layer.open(indices, self.verifier.config.cap_log),
                })
            })
            .collect();
        FriProof {
            sumcheck: messages,
            final_value,
            witness_packets,
            parameter_packets,
            layers,
        }
    }
}

impl<M: EmbedInto<F>> FriVerifier<M> {
    pub(crate) fn bind_parameters(&self, transcript: &mut Transcript) {
        self.config.absorb(transcript);
        transcript.absorb(b"fri-parameters", &self.root);
    }

    pub(crate) fn verify(
        &self,
        root: &Digest,
        point: &[F],
        claims: &[F],
        beta: F,
        proof: &FriProof<M>,
        transcript: &mut Transcript,
    ) -> Result<(), CastorError> {
        use CastorError::InvalidProof;
        let arities: Vec<_> = self.config.arities(self.log_cols).collect();
        if proof.sumcheck.len() != self.log_cols
            || proof.layers.len() + 1 != arities.len()
            || claims.len() != self.spectra_count + 1
        {
            return Err(InvalidProof("FRI shape"));
        }
        let powers = beta_powers(beta, self.spectra_count);
        let mut sum = combine_scalar(claims[0], &claims[1..], &powers);
        let mut challenges = Vec::with_capacity(self.log_cols);
        let mut messages = proof.sumcheck.iter();
        for (layer, &arity) in arities.iter().enumerate() {
            for &[p0, c2] in messages.by_ref().take(arity) {
                let r = quadratic_challenge([p0, c2], transcript);
                sum = p0 + r * (sum + c2 + r * c2);
                challenges.push(r);
            }
            if let Some(layer) = proof.layers.get(layer) {
                transcript.absorb(b"fri-layer-root", &layer.root);
            }
        }
        if sum != proof.final_value * eq_points(point, &challenges) {
            return Err(InvalidProof("FRI evaluation sumcheck endpoint"));
        }
        transcript.absorb_fields(b"fri-final", &[proof.final_value]);

        let indices = self.queries(transcript);
        let initial_log = self.log_cols + self.config.log_blowup - arities[0];
        let cap = self.config.cap_log.min(initial_log);
        let packet_size = 1usize << arities[0];
        if !verify(
            root,
            &indices,
            &proof.witness_packets,
            packet_size,
            initial_log,
            cap,
        ) || !verify(
            &self.root,
            &indices,
            &proof.parameter_packets,
            packet_size * self.spectra_count,
            initial_log,
            cap,
        ) {
            return Err(InvalidProof("FRI initial packet authentication"));
        }

        let mut initial_values = F::zero_vec(proof.witness_packets.values.len());
        combine_cosets_into(
            &proof.witness_packets.values,
            &proof.parameter_packets.values,
            &powers,
            packet_size,
            &mut initial_values,
        );
        let mut previous: Vec<(usize, F)> = indices
            .iter()
            .copied()
            .zip(initial_values.chunks_exact(packet_size))
            .map(|(q, packet)| (q, fold_packet(q, packet, &challenges[..arities[0]])))
            .collect();
        let mut used = arities[0];
        let mut current_indices = indices;
        for (layer, &arity) in proof.layers.iter().zip(&arities[1..]) {
            let width = 1usize << arity;
            current_indices = shifted(&current_indices, arity);
            let leaf_log = self.log_cols + self.config.log_blowup - used - arity;
            if !verify(
                &layer.root,
                &current_indices,
                &layer.packets,
                width,
                leaf_log,
                self.config.cap_log.min(leaf_log),
            ) {
                return Err(InvalidProof("FRI folded packet authentication"));
            }
            // Two-pointer sorted scan (both `previous` and `current_indices` are sorted ascending).
            let mut pkt_cursor = 0;
            for (index, value) in previous {
                let target = index >> arity;
                while current_indices[pkt_cursor] < target {
                    pkt_cursor += 1;
                }
                debug_assert_eq!(current_indices[pkt_cursor], target);
                if layer.packets.values[pkt_cursor * width + (index & (width - 1))] != value {
                    return Err(InvalidProof("FRI fold consistency"));
                }
            }
            previous = current_indices
                .iter()
                .copied()
                .zip(layer.packets.values.chunks_exact(width))
                .map(|(q, packet)| (q, fold_packet(q, packet, &challenges[used..used + arity])))
                .collect();
            used += arity;
        }
        if previous
            .iter()
            .any(|&(_, value)| value != proof.final_value)
        {
            return Err(InvalidProof("FRI terminal constant"));
        }
        Ok(())
    }

    fn queries(&self, transcript: &mut Transcript) -> Vec<usize> {
        let width = 1
            << (self.log_cols + self.config.log_blowup - self.config.fold_step.min(self.log_cols));
        transcript.sorted_columns(
            b"fri-queries",
            self.config.initial_queries(self.log_cols),
            width,
        )
    }
}

/// Single-pass AVX-512 deferred-reduction accumulation: `message[i] += Σ powers[p] * spectra[p][i]`.
fn accumulate_spectra<M: EmbedInto<F>>(message: &mut [F], spectra: &[M], powers: &[F]) {
    let cols = message.len();
    let count = powers.len();
    if count == 0 {
        return;
    }
    let tables: Vec<&[M]> = spectra.chunks_exact(cols).collect();
    debug_assert_eq!(tables.len(), count);

    const CHUNK: usize = 256;
    let process_chunk = |(chunk_id, dst): (usize, &mut [F])| {
        let off = chunk_id * CHUNK;
        let len = dst.len();

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if len % 4 == 0 {
            use crate::field::simd::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
            };
            use core::arch::x86_64::_mm512_xor_si512;
            let is_full = TypeId::of::<M>() == TypeId::of::<F4Poly128>();
            let pow_prepped: Vec<(core::arch::x86_64::__m512i, core::arch::x86_64::__m512i)> =
                powers
                    .iter()
                    .map(|&pw| unsafe {
                        let b = broadcast_128x4(pw);
                        (b, prep_sum_128x4(b))
                    })
                    .collect();
            if is_full {
                let mut i = 0;
                while i < len {
                    unsafe {
                        let mut acc = Acc128x4::zero();
                        for (t, &(b, s)) in tables.iter().zip(&pow_prepped) {
                            let ptr = t.as_ptr().cast::<F4Poly128>().add(off + i);
                            acc.mac_prepped(load_128x4(ptr), b, s);
                        }
                        let cur = load_128x4(dst.as_ptr().add(i));
                        store_128x4(dst.as_mut_ptr().add(i), _mm512_xor_si512(cur, acc.reduce()));
                    }
                    i += 4;
                }
                return;
            } else {
                let mut buf = [F::ZERO; 64];
                let mut pos = 0;
                while pos < len {
                    let blk = (len - pos).min(64);
                    let vecs = blk / 4;
                    let mut accs = [unsafe { Acc128x4::zero() }; 16];
                    for (t, &(b, s)) in tables.iter().zip(&pow_prepped) {
                        M::embed_slice(&t[off + pos..off + pos + blk], &mut buf[..blk]);
                        unsafe {
                            for (v, acc) in accs.iter_mut().enumerate().take(vecs) {
                                acc.mac_prepped(load_128x4(buf.as_ptr().add(v * 4)), b, s);
                            }
                        }
                    }
                    unsafe {
                        for (v, acc) in accs.iter().enumerate().take(vecs) {
                            let cur = load_128x4(dst.as_ptr().add(pos + v * 4));
                            store_128x4(
                                dst.as_mut_ptr().add(pos + v * 4),
                                _mm512_xor_si512(cur, acc.reduce()),
                            );
                        }
                    }
                    pos += blk;
                }
                return;
            }
        }

        for (t, &pw) in tables.iter().zip(powers) {
            for (d, &x) in dst.iter_mut().zip(&t[off..off + len]) {
                *d += pw * x.embed();
            }
        }
    };

    if cols >= 2048 {
        message
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(process_chunk);
    } else {
        message
            .chunks_mut(CHUNK)
            .enumerate()
            .for_each(process_chunk);
    }
}

/// Split-eq quadratic sumcheck round message `[p0, c2]` without materializing full `eq_table(point)`.
///
/// Using `e[2i] = prefix * (1 + x0) * suffix[i]` and `e[2i] + e[2i+1] = prefix * suffix[i]`:
///   `s0 = ∑ f[2i] * suffix[i]`
///   `s1 = ∑ (f[2i] + f[2i+1]) * suffix[i]`
///   `p0 = prefix * (1 + x0) * s0`, `c2 = prefix * s1`.
fn split_eq_quadratic_message(table: &[F], rem_point: &[F], prefix: F) -> [F; 2] {
    let n = table.len();
    debug_assert_eq!(n, 1usize << rem_point.len());
    let x0 = rem_point[0];
    let tail = &rem_point[1..];
    if n < 8 {
        let suffix = eq_table(tail);
        let mut s0 = F::ZERO;
        let mut s1 = F::ZERO;
        for (pair, &suf) in table.chunks_exact(2).zip(&suffix) {
            s0 += pair[0] * suf;
            s1 += (pair[0] + pair[1]) * suf;
        }
        return [prefix * (F::ONE + x0) * s0, prefix * s1];
    }

    let inner_bits = (tail.len() / 2).max(2);
    let (inner_pt, outer_pt) = tail.split_at(inner_bits);
    let inner = eq_table(inner_pt);
    let outer = eq_table(outer_pt);
    let tile_elems = 2 * inner.len();

    let eval_tile = |(tile, &hi_w): (usize, &F)| -> [F; 2] {
        let slice = &table[tile * tile_elems..(tile + 1) * tile_elems];
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        {
            use crate::field::simd::avx512::{Acc128x4, load_128x4, prep_sum_128x4};
            use core::arch::x86_64::*;
            unsafe {
                let mut acc0 = Acc128x4::zero();
                let mut acc1 = Acc128x4::zero();
                let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
                let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
                let s_ptr = slice.as_ptr();
                let i_ptr = inner.as_ptr();
                let mut o = 0;
                while o < inner.len() {
                    let z0 = load_128x4(s_ptr.add(2 * o));
                    let z1 = load_128x4(s_ptr.add(2 * o + 4));
                    let f0 = _mm512_permutex2var_epi64(z0, idx_even, z1);
                    let f1 = _mm512_permutex2var_epi64(z0, idx_odd, z1);
                    let diff = _mm512_xor_si512(f0, f1);
                    let suf = load_128x4(i_ptr.add(o));
                    let suf_sum = prep_sum_128x4(suf);
                    acc0.mac_prepped(f0, suf, suf_sum);
                    acc1.mac_prepped(diff, suf, suf_sum);
                    o += 4;
                }
                [
                    hi_w * acc0.reduce_horizontal(),
                    hi_w * acc1.reduce_horizontal(),
                ]
            }
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            let mut s0 = F::ZERO;
            let mut s1 = F::ZERO;
            for (pair, &suf) in slice.chunks_exact(2).zip(&inner) {
                s0 += pair[0] * suf;
                s1 += (pair[0] + pair[1]) * suf;
            }
            [hi_w * s0, hi_w * s1]
        }
    };

    let [s0, s1] = if n >= 8192 {
        outer
            .par_iter()
            .enumerate()
            .with_min_len(2)
            .map(eval_tile)
            .par_fold_reduce(|| [F::ZERO; 2], add2, add2)
    } else {
        outer
            .iter()
            .enumerate()
            .map(eval_tile)
            .fold([F::ZERO; 2], add2)
    };
    [prefix * (F::ONE + x0) * s0, prefix * s1]
}

#[inline(always)]
fn add2(a: [F; 2], b: [F; 2]) -> [F; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn beta_powers(beta: F, count: usize) -> Vec<F> {
    (0..count)
        .scan(beta, |power, _| {
            let current = *power;
            *power *= beta;
            Some(current)
        })
        .collect()
}

fn combine_scalar(value: F, parameters: &[F], powers: &[F]) -> F {
    parameters
        .iter()
        .zip(powers)
        .fold(value, |sum, (&parameter, &power)| sum + power * parameter)
}

fn shifted(indices: &[usize], arity: usize) -> Vec<usize> {
    let mut next: Vec<_> = indices.iter().map(|&index| index >> arity).collect();
    next.dedup();
    next
}

fn quadratic_challenge(message: [F; 2], transcript: &mut Transcript) -> F {
    transcript.absorb_fields(b"fri-quadratic", &message);
    transcript.field(b"fri-fold")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::F4Poly64;
    use crate::poly::dot;

    fn values(seed: u128, count: usize) -> Vec<F> {
        (0..count as u128)
            .map(|i| F::from_repr((197 * i + seed).wrapping_pow(3) << 47))
            .collect()
    }

    #[test]
    fn fri_budget_matches_expected_bounds() {
        let budget = FriConfig::default().budget(19).unwrap();
        assert!(budget.path_sampling_bits >= 103.0);
        assert!((budget.folding_bits - 104.01181).abs() < 0.00001);
    }

    #[test]
    fn batch_opens_dynamic_and_static_root_with_ragged_folds() {
        let bits = 7;
        let witness = values(21, 1 << bits);
        let spectra = values(51, 3 << bits);
        let point = values(89, bits);
        let beta = F::from_repr(373);
        let chi = eq_table(&point);
        let claims: Vec<_> = std::iter::once(witness.as_slice())
            .chain(spectra.chunks_exact(1 << bits))
            .map(|table| dot(&chi, table))
            .collect();
        for step in [1, 2, 3, 8] {
            let backend = FriBackend::setup(
                FriConfig {
                    fold_step: step,
                    queries: 13,
                    cap_log: 2,
                    ..FriConfig::default()
                },
                bits,
                &spectra,
            )
            .unwrap();
            let data = backend.commit(&witness);
            let transcript = || Transcript::new(b"backend-test");
            let proof = backend.prove(
                &data,
                witness.clone(),
                &spectra,
                &point,
                beta,
                &mut transcript(),
            );
            backend
                .verifier
                .verify(
                    &data.root(),
                    &point,
                    &claims,
                    beta,
                    &proof,
                    &mut transcript(),
                )
                .unwrap();
            let mut bytes = Vec::new();
            proof.write_bytes(&mut bytes);
            assert_eq!(proof.size_bytes(), bytes.len());

            let mut changed = proof.clone();
            changed.parameter_packets.values[0] += F::ONE;
            assert!(
                backend
                    .verifier
                    .verify(
                        &data.root(),
                        &point,
                        &claims,
                        beta,
                        &changed,
                        &mut transcript()
                    )
                    .is_err()
            );
            let mut changed = proof.clone();
            changed.final_value += F::ONE;
            assert!(
                backend
                    .verifier
                    .verify(
                        &data.root(),
                        &point,
                        &claims,
                        beta,
                        &changed,
                        &mut transcript()
                    )
                    .is_err()
            );
            let mut changed = proof.clone();
            if let Some(layer) = changed.layers.first_mut() {
                layer.packets.values[0] += F::ONE;
                assert!(
                    backend
                        .verifier
                        .verify(
                            &data.root(),
                            &point,
                            &claims,
                            beta,
                            &changed,
                            &mut transcript()
                        )
                        .is_err()
                );
            }
            for i in 0..claims.len() {
                let mut changed = claims.clone();
                changed[i] += F::ONE;
                assert!(
                    backend
                        .verifier
                        .verify(
                            &data.root(),
                            &point,
                            &changed,
                            beta,
                            &proof,
                            &mut transcript()
                        )
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn narrow_multiplier_fri_backend_complete() {
        let bits = 10;
        let witness = values(11, 1 << bits);
        let spectra: Vec<F4Poly64> = (0..(3u64 << bits))
            .map(|i| F4Poly64::from_repr((99 * i + 28).wrapping_pow(2) << 17))
            .collect();
        let point = values(77, bits);
        let beta = F::from_repr(919);
        let chi = eq_table(&point);
        let claims: Vec<_> = std::iter::once(dot(&chi, &witness))
            .chain(spectra.chunks_exact(1 << bits).map(|t| dot(&chi, t)))
            .collect();
        let backend = FriBackend::setup(
            FriConfig {
                fold_step: 2,
                queries: 19,
                cap_log: 2,
                ..FriConfig::default()
            },
            bits,
            &spectra,
        )
        .unwrap();
        let data = backend.commit(&witness);
        let transcript = || Transcript::new(b"narrow-fri");
        let proof = backend.prove(
            &data,
            witness.clone(),
            &spectra,
            &point,
            beta,
            &mut transcript(),
        );
        backend
            .verifier
            .verify(
                &data.root(),
                &point,
                &claims,
                beta,
                &proof,
                &mut transcript(),
            )
            .unwrap();
    }

    #[test]
    fn full_domain_f4poly16_fri_backend_complete() {
        use crate::field::F4Poly16;

        // `log_cols + log_blowup == 16 == F4Poly16::BITS` exercises the exact full-domain boundary.
        let bits = 15;
        let witness = values(23, 1 << bits);
        let spectra: Vec<F4Poly16> = (0..(1u32 << bits))
            .map(|i| F4Poly16::from_repr((i.wrapping_mul(251).wrapping_add(17)) as u16))
            .collect();
        let point = values(41, bits);
        let beta = F::from_repr(12345);
        let chi = eq_table(&point);
        let claims = vec![dot(&chi, &witness), dot(&chi, &spectra)];
        let backend = FriBackend::setup(
            FriConfig {
                log_blowup: 1,
                fold_step: 3,
                queries: 16,
                cap_log: 2,
            },
            bits,
            &spectra,
        )
        .unwrap();
        let data = backend.commit(&witness);
        let transcript = || Transcript::new(b"full-domain-f4poly16-fri");
        let proof = backend.prove(&data, witness, &spectra, &point, beta, &mut transcript());
        backend
            .verifier
            .verify(
                &data.root(),
                &point,
                &claims,
                beta,
                &proof,
                &mut transcript(),
            )
            .unwrap();
    }
}
