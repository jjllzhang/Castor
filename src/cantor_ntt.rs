//! Native Additive LCH (Cantor-basis) NTT and 1-mul-per-pair RS folding for `F4Poly*`.
//!
//! Uses the Boolean-Lagrange novel polynomial basis `L_i^(k)(X)` defined recursively by:
//!   `L_0^(0)(X) = 1`
//!   `L_{2i}^(k)(X)   = (1 + X) · L_i^(k-1)(s_1(X))`
//!   `L_{2i+1}^(k)(X) =      X  · L_i^(k-1)(s_1(X))`
//! where `s_1(X) = X² + X` maps `domain_point(2q)` and `domain_point(2q + 1)` both to
//! `domain_point(q)` under our consistent Cantor bases `v_0 = 1, v_i² + v_i = v_{i-1}`.
//!
//! This basis has two major advantages:
//! 1. Subfield embeddings commute with encoding (`encode(x).map(embed) == encode(x.map(embed))`).
//! 2. Adjacent-pair RS folding matches MLE interpolation with only **ONE** multiplication per pair:
//!    `fold_pair(q, beta, lo, hi) = lo + (domain_point(2q) + beta) * (lo + hi)`.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use core::any::TypeId;
use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::ChallengeField as F;
use crate::alloc_util::{assume_init_vec, huge_uninit_vec, slice_as_uninit_mut, write_slice};
use crate::field::{BinaryField, EmbedInto};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::field::{F4Poly64, F4Poly128};

/// Precompute odometer XOR steps for advancing `domain_point(index << shift)` when `index`
/// increments by `1`: if `tz = index.trailing_ones()`, XOR by `steps[tz]`.
#[inline]
fn odometer_steps<T: BinaryField>(shift: usize, max_bits: usize) -> Vec<T> {
    let mut steps = Vec::with_capacity(max_bits);
    let mut acc = T::ZERO;
    for k in 0..max_bits {
        acc += T::cantor_basis(shift + k);
        steps.push(acc);
    }
    steps
}

/// Evaluate a novel-basis table `coeffs` (length `2^k`) on the additive RS domain of size
/// `2^(k + log_blowup)` directly in `T` with zero basis conversions.
pub(crate) fn encode<T: BinaryField>(coeffs: &[T], log_blowup: usize) -> Vec<T> {
    let k_len = coeffs.len();
    assert!(k_len.is_power_of_two());
    let log_k = k_len.ilog2() as usize;
    let total_log = log_k + log_blowup;
    assert!(total_log <= T::BITS, "NTT domain exceeds field dimension");

    let n = k_len << log_blowup;
    let mut out_uninit = huge_uninit_vec::<T>(n);
    // Replicate `coeffs` into each coset in parallel chunks (utilizing all cores even when `blowup == 1`).
    let copy_chunk = k_len.min(8192);
    let mask = k_len - 1;
    out_uninit
        .par_chunks_exact_mut(copy_chunk)
        .enumerate()
        .for_each(|(chunk_idx, dst)| {
            let src_off = (chunk_idx * copy_chunk) & mask;
            write_slice(dst, &coeffs[src_off..src_off + copy_chunk]);
        });
    // SAFETY: Every chunk of `out_uninit` was initialized by `write_slice` above.
    let mut out = unsafe { assume_init_vec(out_uninit) };

    if log_k == 0 {
        return out;
    }

    // Top stages `s = log_k - 1` down to `TILE_LOG` (each block exceeds L2), parallelized
    // across sub-blocks; then bottom stages `min(log_k, TILE_LOG) - 1` down to `0` run
    // completely inside each core's L2/L1 cache!
    const TILE_LOG: usize = 13; // 8192 elems = 128 KiB (`F4Poly128`) or 64 KiB (`F4Poly64`)
    let split = log_k.min(TILE_LOG);

    for s in (split..log_k).rev() {
        let half = 1usize << s;
        let step = half << 1;
        out.par_chunks_exact_mut(step)
            .enumerate()
            .for_each(|(q, block)| {
                let tw = T::domain_point(q << 1);
                let (lo, hi) = block.split_at_mut(half);
                if half >= 4096 {
                    lo.par_chunks_mut(2048)
                        .zip(hi.par_chunks_mut(2048))
                        .for_each(|(l, h)| ntt_butterfly_slice(l, h, tw));
                } else {
                    ntt_butterfly_slice(lo, hi, tw);
                }
            });
    }

    let tile_len = 1usize << split;
    // `q` spans `0..2^(total_log - 1)`, so valid carry bit positions are `0..total_log - 1`
    // (using `cantor_basis(1..=total_log - 1)`, safe even when `total_log == T::BITS`).
    let steps = odometer_steps::<T>(1, total_log.saturating_sub(1));
    out.par_chunks_exact_mut(tile_len)
        .enumerate()
        .for_each(|(tile_id, tile)| {
            ntt_tile_inplace(tile, split, tile_id, &steps);
        });

    out
}

/// Multilinear evaluation point `p(j) = (domain_point(j), domain_point(j >> 1), ..., domain_point(j >> (log_k - 1)))`
/// such that `encode(m, log_blowup)[j] == <m, eq(p(j), ·)>` for every `m` of length `1 << log_k`.
#[allow(dead_code)]
pub(crate) fn eval_point_for_index(index: usize, log_k: usize) -> Vec<F> {
    (0..log_k).map(|l| F::domain_point(index >> l)).collect()
}

/// Transpose of `encode`: given sparse codeword evaluations `(j_r, w_r)` over domain size
/// `n = 1 << (log_k + log_blowup)`, returns `G^T y = ∑ w_r * eq(p(j_r), ·)` of length `1 << log_k`.
///
/// Exploits the symmetry of every Cantor butterfly `[[1+tw, tw], [tw, 1+tw]]`: running the
/// identical butterflies in reverse stage order `s = 0..log_k` and summing the `1 << log_blowup`
/// cosets gives the exact transpose.
#[allow(dead_code)]
pub(crate) fn transpose_encode_sparse(
    entries: &[(usize, F)],
    log_k: usize,
    log_blowup: usize,
) -> Vec<F> {
    let k_len = 1usize << log_k;
    let total_log = log_k + log_blowup;
    let n = 1usize << total_log;
    let mut buf = F::zero_vec(n);
    for &(idx, w) in entries {
        debug_assert!(idx < n);
        buf[idx] += w;
    }

    if log_k > 0 {
        const TILE_LOG: usize = 13;
        let split = log_k.min(TILE_LOG);
        let tile_len = 1usize << split;
        let steps = odometer_steps::<F>(1, total_log.saturating_sub(1));

        // Bottom stages `s = 0..split` inside L2-resident tiles.
        let run_tile = |(tile_id, tile): (usize, &mut [F])| {
            for s in 0..split {
                let half = 1usize << s;
                let step = half << 1;
                let num_blocks = tile_len >> (s + 1);
                let q_base = tile_id << (split - 1 - s);
                let mut tw = F::domain_point(q_base << 1);
                for local_q in 0..num_blocks {
                    if tw != F::ZERO {
                        let blk = local_q * step;
                        let (lo, hi) = tile[blk..blk + step].split_at_mut(half);
                        ntt_butterfly_slice(lo, hi, tw);
                    }
                    let q = q_base + local_q;
                    let tz = q.trailing_ones() as usize;
                    if tz < steps.len() {
                        tw += steps[tz];
                    }
                }
            }
        };
        if n >= tile_len * 2 {
            buf.par_chunks_exact_mut(tile_len)
                .enumerate()
                .for_each(run_tile);
        } else {
            buf.chunks_exact_mut(tile_len)
                .enumerate()
                .for_each(run_tile);
        }

        // Top stages `s = split..log_k`.
        for s in split..log_k {
            let half = 1usize << s;
            let step = half << 1;
            buf.par_chunks_exact_mut(step)
                .enumerate()
                .for_each(|(q, block)| {
                    let tw = F::domain_point(q << 1);
                    let (lo, hi) = block.split_at_mut(half);
                    if half >= 4096 {
                        lo.par_chunks_mut(2048)
                            .zip(hi.par_chunks_mut(2048))
                            .for_each(|(l, h)| ntt_butterfly_slice(l, h, tw));
                    } else {
                        ntt_butterfly_slice(lo, hi, tw);
                    }
                });
        }
    }

    // Sum all `1 << log_blowup` cosets of length `k_len`.
    let num_cosets = 1usize << log_blowup;
    if num_cosets == 1 {
        return buf;
    }
    let mut out = F::zero_vec(k_len);
    let chunk = 4096.min(k_len);
    if k_len >= 8192 {
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(cid, dst)| {
                let base = cid * chunk;
                dst.copy_from_slice(&buf[base..base + dst.len()]);
                for coset in 1..num_cosets {
                    let src = &buf[coset * k_len + base..coset * k_len + base + dst.len()];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            });
    } else {
        out.copy_from_slice(&buf[..k_len]);
        for coset in 1..num_cosets {
            let src = &buf[coset * k_len..(coset + 1) * k_len];
            for (d, &s) in out.iter_mut().zip(src) {
                *d += s;
            }
        }
    }
    out
}

/// Run all `stages` (`0..stages` top-down: `s = stages - 1` down to `0`) inside a single
/// L2-resident tile `tile` starting at block index `tile_id`.
fn ntt_tile_inplace<T: BinaryField>(tile: &mut [T], stages: usize, tile_id: usize, steps: &[T]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if TypeId::of::<T>() == TypeId::of::<F4Poly128>() && stages >= 3 {
        let slice = unsafe {
            core::slice::from_raw_parts_mut(tile.as_mut_ptr().cast::<F4Poly128>(), tile.len())
        };
        let steps128 =
            unsafe { core::slice::from_raw_parts(steps.as_ptr().cast::<F4Poly128>(), steps.len()) };
        unsafe {
            avx512_ntt::ntt_tile_128(slice, stages, tile_id, steps128);
        }
        return;
    }

    // Generic path (uses AVX-512 `ntt_butterfly_slice` for `half >= 4` on `F4Poly128` and `F4Poly64`).
    for s in (0..stages).rev() {
        let half = 1usize << s;
        let step = half << 1;
        let num_blocks = tile.len() >> (s + 1);
        let q_base = tile_id << (stages - 1 - s);
        let mut tw = T::domain_point(q_base << 1);
        for local_q in 0..num_blocks {
            let blk = local_q * step;
            let (lo, hi) = tile[blk..blk + step].split_at_mut(half);
            ntt_butterfly_slice(lo, hi, tw);
            let q = q_base + local_q;
            let tz = q.trailing_ones() as usize;
            if tz < steps.len() {
                tw += steps[tz];
            }
        }
    }
}

/// Apply `(lo[i], hi[i]) -> (lo[i] + tw * (lo[i] + hi[i]), hi[i] + lo_new)` across slices.
#[inline]
fn ntt_butterfly_slice<T: BinaryField>(lo: &mut [T], hi: &mut [T], tw: T) {
    if tw == T::ZERO {
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    {
        if TypeId::of::<T>() == TypeId::of::<F4Poly128>() && lo.len() >= 4 {
            unsafe {
                let l =
                    core::slice::from_raw_parts_mut(lo.as_mut_ptr().cast::<F4Poly128>(), lo.len());
                let h =
                    core::slice::from_raw_parts_mut(hi.as_mut_ptr().cast::<F4Poly128>(), hi.len());
                let tw128 = *(&tw as *const T).cast::<F4Poly128>();
                avx512_ntt::butterfly_slice_128(l, h, tw128);
            }
            return;
        }
        if TypeId::of::<T>() == TypeId::of::<F4Poly64>() && lo.len() >= 4 {
            unsafe {
                let l =
                    core::slice::from_raw_parts_mut(lo.as_mut_ptr().cast::<F4Poly64>(), lo.len());
                let h =
                    core::slice::from_raw_parts_mut(hi.as_mut_ptr().cast::<F4Poly64>(), hi.len());
                let tw64 = *(&tw as *const T).cast::<F4Poly64>();
                avx512_ntt::butterfly_slice_64(l, h, tw64);
            }
            return;
        }
    }

    for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
        let diff = *a + *b;
        let new_a = *a + tw * diff;
        *a = new_a;
        *b = new_a + diff;
    }
}

/// Single adjacent-pair RS fold (1 multiplication!).
#[cfg(test)]
#[inline(always)]
pub(crate) fn fold_pair(index: usize, beta: F, lo: F, hi: F) -> F {
    lo + (F::domain_point(index << 1) + beta) * (lo + hi)
}

/// Zero-allocation stack-array packet folder for FRI verifier (`packet.len() <= 256`).
#[inline]
pub(crate) fn fold_packet(index: usize, packet: &[F], challenges: &[F]) -> F {
    debug_assert_eq!(packet.len(), 1usize << challenges.len());
    debug_assert!(packet.len() <= 256);
    let mut buf = [F::ZERO; 256];
    let mut width = packet.len();
    buf[..width].copy_from_slice(packet);
    for &beta in challenges {
        width >>= 1;
        let q_base = index * width;
        let mut x_plus_beta = F::domain_point(q_base << 1) + beta;
        for pair in 0..width {
            let lo = buf[2 * pair];
            let hi = buf[2 * pair + 1];
            buf[pair] = lo + x_plus_beta * (lo + hi);
            let q = q_base + pair;
            let tz = q.trailing_ones() as usize;
            // Update `x_plus_beta` in O(1) via Cantor basis XOR (valid up to `tz < 60`).
            let mut delta = F::ZERO;
            for b in 0..=tz {
                delta += F::cantor_basis(1 + b);
            }
            x_plus_beta += delta;
        }
    }
    buf[0]
}

/// Fold a codeword of `F4Poly128` through `challenges.len()` rounds of RS folding in L1-resident
/// blocks (zero intermediate whole-vector allocations!).
pub(crate) fn fold_rounds_128(values: &[F], challenges: &[F]) -> Vec<F> {
    let arity = challenges.len();
    assert!(arity > 0);
    let packet_size = 1usize << arity;
    assert_eq!(values.len() % packet_size, 0);
    let out_len = values.len() >> arity;
    let mut out = huge_uninit_vec::<F>(out_len);

    // Process 64 output elements (`64 << arity` input elements) per L1-resident chunk.
    let chunk_out = out_len.min(64);
    let chunk_in = chunk_out << arity;
    let steps = odometer_steps::<F>(1, (values.len().ilog2() as usize).saturating_sub(1));

    let fold_chunk =
        |(chunk_id, (src_chunk, dst_chunk)): (usize, (&[F], &mut [MaybeUninit<F>]))| {
            let mut scratch_a = [F::ZERO; 1024];
            let mut scratch_b = [F::ZERO; 1024];
            if chunk_in <= 1024 {
                let mut cur_len = chunk_in;
                let mut q_base = chunk_id * (chunk_in >> 1);
                // Round 0: src_chunk -> scratch_a (or directly to dst_chunk if arity == 1)
                if arity == 1 {
                    fold_round_slice_uninit(src_chunk, dst_chunk, challenges[0], q_base, &steps);
                    return;
                }
                cur_len >>= 1;
                fold_round_slice(
                    src_chunk,
                    &mut scratch_a[..cur_len],
                    challenges[0],
                    q_base,
                    &steps,
                );
                let mut in_a = true;
                for &beta in &challenges[1..arity - 1] {
                    q_base >>= 1;
                    let next_len = cur_len >> 1;
                    if in_a {
                        fold_round_slice(
                            &scratch_a[..cur_len],
                            &mut scratch_b[..next_len],
                            beta,
                            q_base,
                            &steps,
                        );
                    } else {
                        fold_round_slice(
                            &scratch_b[..cur_len],
                            &mut scratch_a[..next_len],
                            beta,
                            q_base,
                            &steps,
                        );
                    }
                    cur_len = next_len;
                    in_a = !in_a;
                }
                q_base >>= 1;
                let src_final = if in_a {
                    &scratch_a[..cur_len]
                } else {
                    &scratch_b[..cur_len]
                };
                fold_round_slice_uninit(
                    src_final,
                    dst_chunk,
                    challenges[arity - 1],
                    q_base,
                    &steps,
                );
            } else {
                // Very large arity (`fold_step >= 5`): fall back to packet-by-packet stack folding.
                let base_q = chunk_id * chunk_out;
                for (i, (pkt, dst)) in src_chunk
                    .chunks_exact(packet_size)
                    .zip(dst_chunk.iter_mut())
                    .enumerate()
                {
                    dst.write(fold_packet(base_q + i, pkt, challenges));
                }
            }
        };

    if out_len >= 1024 {
        values
            .par_chunks_exact(chunk_in)
            .zip(out.par_chunks_exact_mut(chunk_out))
            .enumerate()
            .for_each(fold_chunk);
    } else {
        values
            .chunks_exact(chunk_in)
            .zip(out.chunks_exact_mut(chunk_out))
            .enumerate()
            .for_each(fold_chunk);
    }
    // SAFETY: Every output chunk of `out` was initialized by `fold_chunk`.
    unsafe { assume_init_vec(out) }
}

/// Fused Layer-0 `combine(witness_word, coset_params, powers)` + `arity` rounds of RS folding
/// in L1 cache — completely eliminates the 16 MiB `virtual_word` allocation and second DRAM pass!
///
/// `parameters` is stored in coset-contiguous layout `[coset][param_idx][offset_in_coset]`,
/// where each coset has `packet_size = 1 << arity` positions and `powers.len()` parameters.
pub(crate) fn combine_and_fold_rounds<M: EmbedInto<F>>(
    witness_word: &[F],
    parameters: &[M],
    powers: &[F],
    challenges: &[F],
) -> Vec<F> {
    let arity = challenges.len();
    assert!(arity > 0);
    let packet_size = 1usize << arity;
    let count = powers.len();
    assert_eq!(witness_word.len() % packet_size, 0);
    let out_len = witness_word.len() >> arity;
    assert_eq!(parameters.len(), out_len * count * packet_size);

    let mut out = huge_uninit_vec::<F>(out_len);
    let steps = odometer_steps::<F>(1, (witness_word.len().ilog2() as usize).saturating_sub(1));

    // Choose L1-resident chunk of output cosets so `chunk_in = chunk_out * packet_size <= 512`.
    let chunk_out = out_len.min((512 / packet_size).max(1));
    let chunk_in = chunk_out * packet_size;
    let param_chunk = chunk_out * count * packet_size;

    type CombineChunk<'a, M> = (usize, ((&'a [F], &'a [M]), &'a mut [MaybeUninit<F>]));
    let run_chunk = |(chunk_id, ((w_chunk, p_chunk), dst_chunk)): CombineChunk<'_, M>| {
        let mut combined = [F::ZERO; 512];
        let mut scratch = [F::ZERO; 256];
        if chunk_in <= 512 {
            combine_cosets_into(
                w_chunk,
                p_chunk,
                powers,
                packet_size,
                &mut combined[..chunk_in],
            );
            let mut q_base = chunk_id * (chunk_in >> 1);
            if arity == 1 {
                fold_round_slice_uninit(
                    &combined[..chunk_in],
                    dst_chunk,
                    challenges[0],
                    q_base,
                    &steps,
                );
                return;
            }
            let mut cur_len = chunk_in >> 1;
            fold_round_slice(
                &combined[..chunk_in],
                &mut scratch[..cur_len],
                challenges[0],
                q_base,
                &steps,
            );
            let mut in_scratch = true;
            for &beta in &challenges[1..arity - 1] {
                q_base >>= 1;
                let next_len = cur_len >> 1;
                if in_scratch {
                    fold_round_slice(
                        &scratch[..cur_len],
                        &mut combined[..next_len],
                        beta,
                        q_base,
                        &steps,
                    );
                } else {
                    fold_round_slice(
                        &combined[..cur_len],
                        &mut scratch[..next_len],
                        beta,
                        q_base,
                        &steps,
                    );
                }
                cur_len = next_len;
                in_scratch = !in_scratch;
            }
            q_base >>= 1;
            let src_final = if in_scratch {
                &scratch[..cur_len]
            } else {
                &combined[..cur_len]
            };
            fold_round_slice_uninit(src_final, dst_chunk, challenges[arity - 1], q_base, &steps);
        } else {
            // Very large packet_size (> 512): combine one packet at a time.
            let mut pkt_buf = F::zero_vec(packet_size);
            let base_q = chunk_id * chunk_out;
            for i in 0..chunk_out {
                combine_cosets_into(
                    &w_chunk[i * packet_size..(i + 1) * packet_size],
                    &p_chunk[i * count * packet_size..(i + 1) * count * packet_size],
                    powers,
                    packet_size,
                    &mut pkt_buf,
                );
                dst_chunk[i].write(fold_packet(base_q + i, &pkt_buf, challenges));
            }
        }
    };

    if out_len >= 1024 {
        witness_word
            .par_chunks_exact(chunk_in)
            .zip(parameters.par_chunks_exact(param_chunk))
            .zip(out.par_chunks_exact_mut(chunk_out))
            .enumerate()
            .for_each(run_chunk);
    } else {
        witness_word
            .chunks_exact(chunk_in)
            .zip(parameters.chunks_exact(param_chunk))
            .zip(out.chunks_exact_mut(chunk_out))
            .enumerate()
            .for_each(run_chunk);
    }
    // SAFETY: Every output chunk of `out` was initialized by `run_chunk`.
    unsafe { assume_init_vec(out) }
}

/// Combine a single coset-contiguous packet `[param_idx][offset_in_coset]` with `witness_packet`
/// into `dst` (used by both `combine_and_fold_rounds` and `FriVerifier::verify`).
#[inline]
pub(crate) fn combine_cosets_into<M: EmbedInto<F>>(
    w_chunk: &[F],
    p_chunk: &[M],
    powers: &[F],
    packet_size: usize,
    dst: &mut [F],
) {
    let count = powers.len();
    let num_cosets = w_chunk.len() / packet_size;
    debug_assert_eq!(dst.len(), w_chunk.len());
    debug_assert_eq!(p_chunk.len(), num_cosets * count * packet_size);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if packet_size >= 4 && packet_size.is_multiple_of(4) {
        use crate::field::simd::avx512::{
            Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::_mm512_xor_si512;
        let is_full = TypeId::of::<M>() == TypeId::of::<F4Poly128>();
        if is_full {
            let p128 = unsafe {
                core::slice::from_raw_parts(p_chunk.as_ptr().cast::<F4Poly128>(), p_chunk.len())
            };
            // Precompute broadcast powers (typically 1..7 entries!).
            let mut pow_b = [unsafe { core::arch::x86_64::_mm512_setzero_si512() }; 8];
            let mut pow_s = [unsafe { core::arch::x86_64::_mm512_setzero_si512() }; 8];
            let small_count = count <= 8;
            if small_count {
                for (k, &pw) in powers.iter().enumerate() {
                    unsafe {
                        let b = broadcast_128x4(pw);
                        pow_b[k] = b;
                        pow_s[k] = prep_sum_128x4(b);
                    }
                }
            }
            for c in 0..num_cosets {
                let w_off = c * packet_size;
                let p_base = c * count * packet_size;
                let mut o = 0;
                while o < packet_size {
                    unsafe {
                        let mut acc = Acc128x4::zero();
                        for k in 0..count {
                            let pv = load_128x4(p128.as_ptr().add(p_base + k * packet_size + o));
                            if small_count {
                                acc.mac_prepped(pv, pow_b[k], pow_s[k]);
                            } else {
                                let b = broadcast_128x4(powers[k]);
                                acc.mac_prepped(pv, b, prep_sum_128x4(b));
                            }
                        }
                        let wv = load_128x4(w_chunk.as_ptr().add(w_off + o));
                        let combined = _mm512_xor_si512(wv, acc.reduce());
                        store_128x4(dst.as_mut_ptr().add(w_off + o), combined);
                    }
                    o += 4;
                }
            }
            return;
        } else {
            // Narrow `M` (e.g., `F4Poly64`): batch up to 64 elements per parameter via GFNI embed!
            let mut pow_b = [unsafe { core::arch::x86_64::_mm512_setzero_si512() }; 8];
            let mut pow_s = [unsafe { core::arch::x86_64::_mm512_setzero_si512() }; 8];
            let small_count = count <= 8;
            if small_count {
                for (k, &pw) in powers.iter().enumerate() {
                    unsafe {
                        let b = broadcast_128x4(pw);
                        pow_b[k] = b;
                        pow_s[k] = prep_sum_128x4(b);
                    }
                }
            }
            // Group `cosets_per_batch` cosets so `cosets_per_batch * packet_size == 64` when possible.
            let cosets_per_batch = (64 / packet_size).max(1);
            let mut raw_buf = [M::ZERO; 64];
            let mut emb_buf = [F::ZERO; 64];
            let mut c = 0;
            while c < num_cosets {
                let batch = (num_cosets - c).min(cosets_per_batch);
                let elems = batch * packet_size;
                if elems <= 64 {
                    // Start `dst` with `w_chunk`
                    dst[c * packet_size..c * packet_size + elems]
                        .copy_from_slice(&w_chunk[c * packet_size..c * packet_size + elems]);
                    // Accumulate all `count` parameters into `Acc128x4`? Better: per parameter
                    // gather `elems` elements from the `batch` cosets -> ONE GFNI `embed_slice`!
                    let mut accs = [unsafe { Acc128x4::zero() }; 16];
                    let vecs = elems / 4;
                    for k in 0..count {
                        for b_idx in 0..batch {
                            let src_off = ((c + b_idx) * count + k) * packet_size;
                            raw_buf[b_idx * packet_size..(b_idx + 1) * packet_size]
                                .copy_from_slice(&p_chunk[src_off..src_off + packet_size]);
                        }
                        M::embed_slice(&raw_buf[..elems], &mut emb_buf[..elems]);
                        unsafe {
                            let (pb, ps) = if small_count {
                                (pow_b[k], pow_s[k])
                            } else {
                                let b = broadcast_128x4(powers[k]);
                                (b, prep_sum_128x4(b))
                            };
                            for (v, acc) in accs.iter_mut().enumerate().take(vecs) {
                                acc.mac_prepped(load_128x4(emb_buf.as_ptr().add(v * 4)), pb, ps);
                            }
                        }
                    }
                    unsafe {
                        let base = c * packet_size;
                        for (v, acc) in accs.iter().enumerate().take(vecs) {
                            let wv = load_128x4(dst.as_ptr().add(base + v * 4));
                            store_128x4(
                                dst.as_mut_ptr().add(base + v * 4),
                                _mm512_xor_si512(wv, acc.reduce()),
                            );
                        }
                    }
                    c += batch;
                } else {
                    break;
                }
            }
            if c == num_cosets {
                return;
            }
        }
    }

    // Portable fallback
    for c in 0..num_cosets {
        let w_off = c * packet_size;
        dst[w_off..w_off + packet_size].copy_from_slice(&w_chunk[w_off..w_off + packet_size]);
        for (k, &pw) in powers.iter().enumerate() {
            let p_off = (c * count + k) * packet_size;
            for o in 0..packet_size {
                dst[w_off + o] += pw * p_chunk[p_off + o].embed();
            }
        }
    }
}

/// Fold a single RS round `src` (len `2*m`) -> uninitialized `dst` (len `m`) starting at pair index `q_base`.
#[inline]
fn fold_round_slice_uninit(
    src: &[F],
    dst: &mut [MaybeUninit<F>],
    beta: F,
    q_base: usize,
    steps: &[F],
) {
    let m = dst.len();
    debug_assert_eq!(src.len(), 2 * m);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if m >= 4 && q_base.is_multiple_of(4) {
        unsafe {
            avx512_ntt::fold_round_128_uninit(src, dst, beta, q_base);
        }
        return;
    }

    let mut x_plus_beta = F::domain_point(q_base << 1) + beta;
    for (i, pair) in src.chunks_exact(2).enumerate() {
        dst[i].write(pair[0] + x_plus_beta * (pair[0] + pair[1]));
        let q = q_base + i;
        let tz = q.trailing_ones() as usize;
        if tz < steps.len() {
            x_plus_beta += steps[tz];
        }
    }
}

/// Fold a single RS round `src` (len `2*m`) -> `dst` (len `m`) starting at pair index `q_base`.
#[inline]
fn fold_round_slice(src: &[F], dst: &mut [F], beta: F, q_base: usize, steps: &[F]) {
    // SAFETY: `fold_round_slice_uninit` only writes initialized `F` values.
    fold_round_slice_uninit(
        src,
        unsafe { slice_as_uninit_mut(dst) },
        beta,
        q_base,
        steps,
    );
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
mod avx512_ntt {
    use core::arch::x86_64::*;

    use crate::field::simd::avx512::{
        broadcast_64x4_expanded, broadcast_128x4, expand_64x4, load_128x4, mul_64x4_prepped,
        mul_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
    };
    use crate::field::{BinaryField, F4Poly64, F4Poly128};

    #[inline(always)]
    pub(crate) unsafe fn butterfly_slice_128(
        lo: &mut [F4Poly128],
        hi: &mut [F4Poly128],
        tw: F4Poly128,
    ) {
        let (lc, lt) = lo.as_chunks_mut::<4>();
        let (hc, ht) = hi.as_chunks_mut::<4>();
        unsafe {
            let right = broadcast_128x4(tw);
            let right_sum = prep_sum_128x4(right);
            for (l, h) in lc.iter_mut().zip(hc) {
                let a = load_128x4(l.as_ptr());
                let b = load_128x4(h.as_ptr());
                let diff = _mm512_xor_si512(a, b);
                let new_a = _mm512_xor_si512(a, mul_128x4_prepped(diff, right, right_sum));
                let new_b = _mm512_xor_si512(new_a, diff);
                store_128x4(l.as_mut_ptr(), new_a);
                store_128x4(h.as_mut_ptr(), new_b);
            }
        }
        for (a, b) in lt.iter_mut().zip(ht) {
            let diff = *a + *b;
            let new_a = *a + tw * diff;
            *a = new_a;
            *b = new_a + diff;
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn butterfly_slice_64(
        lo: &mut [F4Poly64],
        hi: &mut [F4Poly64],
        tw: F4Poly64,
    ) {
        let (lc, lt) = lo.as_chunks_mut::<4>();
        let (hc, ht) = hi.as_chunks_mut::<4>();
        unsafe {
            let (right, right_sum) = broadcast_64x4_expanded(tw);
            for (l, h) in lc.iter_mut().zip(hc) {
                let a = _mm256_loadu_si256(l.as_ptr().cast());
                let b = _mm256_loadu_si256(h.as_ptr().cast());
                let diff = _mm256_xor_si256(a, b);
                let prod = mul_64x4_prepped(expand_64x4(diff), right, right_sum);
                let new_a = _mm256_xor_si256(a, prod);
                let new_b = _mm256_xor_si256(new_a, diff);
                _mm256_storeu_si256(l.as_mut_ptr().cast(), new_a);
                _mm256_storeu_si256(h.as_mut_ptr().cast(), new_b);
            }
        }
        for (a, b) in lt.iter_mut().zip(ht) {
            let diff = *a + *b;
            let new_a = *a + tw * diff;
            *a = new_a;
            *b = new_a + diff;
        }
    }

    /// L2/L1-resident `F4Poly128` NTT tile (`stages >= 3`, all stages vectorized 4-wide including
    /// `s = 1` and `s = 0`!).
    pub(crate) unsafe fn ntt_tile_128(
        tile: &mut [F4Poly128],
        stages: usize,
        tile_id: usize,
        steps: &[F4Poly128],
    ) {
        let len = tile.len();
        // Stages `stages - 1` down to `2` (`half >= 4`)
        for s in (2..stages).rev() {
            let half = 1usize << s;
            let step = half << 1;
            let num_blocks = len >> (s + 1);
            let q_base = tile_id << (stages - 1 - s);
            let mut tw = F4Poly128::domain_point(q_base << 1);
            for local_q in 0..num_blocks {
                if tw != F4Poly128::ZERO {
                    let blk = local_q * step;
                    let (lo, hi) = tile[blk..blk + step].split_at_mut(half);
                    unsafe { butterfly_slice_128(lo, hi, tw) };
                }
                let q = q_base + local_q;
                let tz = q.trailing_ones() as usize;
                if tz < steps.len() {
                    tw += steps[tz];
                }
            }
        }

        // Stage `s = 1` (`half = 2`, `step = 4`): process 2 blocks (8 elements) per iteration!
        unsafe {
            let v1 = F4Poly128::cantor_basis(1);
            let v2 = F4Poly128::cantor_basis(2);
            let tw_delta_s1 = load_128x4([F4Poly128::ZERO, F4Poly128::ZERO, v1, v1].as_ptr());
            let q_base_1 = tile_id << (stages - 2);
            let mut g_tw = F4Poly128::domain_point(q_base_1 << 1);
            let ptr = tile.as_mut_ptr();
            let num_pairs = len / 8;
            for g in 0..num_pairs {
                let p = ptr.add(g * 8);
                let z0 = load_128x4(p); // [u0, u1, v0, v1]
                let z1 = load_128x4(p.add(4)); // [u2, u3, v2, v3]
                let u = _mm512_shuffle_i64x2::<0x44>(z0, z1);
                let v = _mm512_shuffle_i64x2::<0xee>(z0, z1);
                let tw4 = _mm512_xor_si512(broadcast_128x4(g_tw), tw_delta_s1);
                let diff = _mm512_xor_si512(u, v);
                let new_u = _mm512_xor_si512(u, mul_128x4(diff, tw4));
                let new_v = _mm512_xor_si512(new_u, diff);
                store_128x4(p, _mm512_shuffle_i64x2::<0x44>(new_u, new_v));
                store_128x4(p.add(4), _mm512_shuffle_i64x2::<0xee>(new_u, new_v));
                // Advance `g_tw` for `q_group = (q_base_1 >> 1) + g`: bit 0 of `q_group` is bit 1 of `q`!
                let qg = (q_base_1 >> 1) + g;
                let tz = qg.trailing_ones() as usize;
                if tz + 1 < steps.len() {
                    // XOR `v_2 ^ ... ^ v_{2+tz}` = `steps[tz + 1] ^ v_1`
                    g_tw += steps[tz + 1] + v1;
                }
            }

            // Stage `s = 0` (`half = 1`, `step = 2`): process 4 blocks (8 elements) per iteration!
            let tw_delta_s0 = load_128x4([F4Poly128::ZERO, v1, v2, v1 + v2].as_ptr());
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
            let idx_inter0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
            let idx_inter1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
            let q_base_0 = tile_id << (stages - 1);
            let mut g_tw0 = F4Poly128::domain_point(q_base_0 << 1);
            let v12 = v1 + v2;
            for g in 0..num_pairs {
                let p = ptr.add(g * 8);
                let z0 = load_128x4(p);
                let z1 = load_128x4(p.add(4));
                let u = _mm512_permutex2var_epi64(z0, idx_even, z1);
                let v = _mm512_permutex2var_epi64(z0, idx_odd, z1);
                let tw4 = _mm512_xor_si512(broadcast_128x4(g_tw0), tw_delta_s0);
                let diff = _mm512_xor_si512(u, v);
                let new_u = _mm512_xor_si512(u, mul_128x4(diff, tw4));
                let new_v = _mm512_xor_si512(new_u, diff);
                store_128x4(p, _mm512_permutex2var_epi64(new_u, idx_inter0, new_v));
                store_128x4(
                    p.add(4),
                    _mm512_permutex2var_epi64(new_u, idx_inter1, new_v),
                );
                let qg = (q_base_0 >> 2) + g;
                let tz = qg.trailing_ones() as usize;
                if tz + 2 < steps.len() {
                    g_tw0 += steps[tz + 2] + v12;
                }
            }
        }
    }

    /// 4-wide AVX-512 1-mul-per-pair RS folding (`q_base` must be a multiple of 4).
    #[inline]
    pub(crate) unsafe fn fold_round_128_uninit(
        src: &[F4Poly128],
        dst: &mut [core::mem::MaybeUninit<F4Poly128>],
        beta: F4Poly128,
        q_base: usize,
    ) {
        let m = dst.len();
        let groups = m / 4;
        let v1 = F4Poly128::cantor_basis(1);
        let v2 = F4Poly128::cantor_basis(2);
        let max_qg = (q_base >> 2) + groups;
        let step_len = (usize::BITS - max_qg.saturating_sub(1).leading_zeros()) as usize;
        let step_len = step_len.min(F4Poly128::BITS - 3);
        let mut step3 = [F4Poly128::ZERO; 64];
        let mut acc = F4Poly128::ZERO;
        for (k, slot) in step3[..step_len].iter_mut().enumerate() {
            acc += F4Poly128::cantor_basis(3 + k);
            *slot = acc;
        }
        unsafe {
            let delta4 = load_128x4([F4Poly128::ZERO, v1, v2, v1 + v2].as_ptr());
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);

            let mut base_beta = F4Poly128::domain_point(q_base << 1) + beta;
            let s_ptr = src.as_ptr();
            let d_ptr = dst.as_mut_ptr().cast::<F4Poly128>();
            for g in 0..groups {
                let z0 = load_128x4(s_ptr.add(g * 8));
                let z1 = load_128x4(s_ptr.add(g * 8 + 4));
                let lo = _mm512_permutex2var_epi64(z0, idx_even, z1);
                let hi = _mm512_permutex2var_epi64(z0, idx_odd, z1);
                let mult = _mm512_xor_si512(broadcast_128x4(base_beta), delta4);
                let diff = _mm512_xor_si512(lo, hi);
                let out = _mm512_xor_si512(lo, mul_128x4(diff, mult));
                store_128x4(d_ptr.add(g * 4), out);
                if g + 1 < groups {
                    let qg = (q_base >> 2) + g;
                    let tz = qg.trailing_ones() as usize;
                    if tz < step_len {
                        base_beta += step3[tz];
                    }
                }
            }
            for i in (groups * 4)..m {
                let lo = src[2 * i];
                let hi = src[2 * i + 1];
                dst[i].write(lo + (F4Poly128::domain_point((q_base + i) << 1) + beta) * (lo + hi));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::F4Poly64;
    use crate::sumcheck::fold_table;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn subfield_encoding_commutes_with_embedding() {
        let mut rng = StdRng::seed_from_u64(1357);
        let narrow: Vec<F4Poly64> = (0..1 << 11).map(|_| F4Poly64::random(&mut rng)).collect();
        let wide_in: Vec<F> = narrow.iter().copied().map(EmbedInto::embed).collect();
        for blowup in 1..=3 {
            let wide_enc = encode(&wide_in, blowup);
            let lifted_enc: Vec<F> = encode(&narrow, blowup)
                .into_iter()
                .map(EmbedInto::embed)
                .collect();
            assert_eq!(wide_enc, lifted_enc);
        }
    }

    #[test]
    fn rs_folding_matches_mle_binding_and_fused_combine() {
        let mut rng = StdRng::seed_from_u64(2468);
        let log_k = 10;
        let k = 1usize << log_k;
        let table: Vec<F> = (0..k).map(|_| F::random(&mut rng)).collect();
        let point: Vec<F> = (0..log_k).map(|_| F::random(&mut rng)).collect();

        for blowup in 1..=2 {
            let mut code = encode(&table, blowup);
            let mut cur = table.clone();
            for &r in &point {
                for (q, pair) in code.chunks_exact(2).enumerate() {
                    assert_eq!(
                        fold_packet(q, pair, &[r]),
                        fold_pair(q, r, pair[0], pair[1])
                    );
                }
                code = fold_rounds_128(&code, &[r]);
                cur = fold_table(&cur, r);
                assert_eq!(code, encode(&cur, blowup));
            }
            // Also test multi-round `fold_rounds_128` (`arity = 2, 3`) against sequential 1-round!
            for arity in [2usize, 3] {
                let code0 = encode(&table, blowup);
                let multi = fold_rounds_128(&code0, &point[..arity]);
                let mut seq = code0.clone();
                for &r in &point[..arity] {
                    seq = fold_rounds_128(&seq, &[r]);
                }
                assert_eq!(multi, seq);
            }
        }

        // Test fused `combine_and_fold_rounds` with both `F4Poly128` and `F4Poly64` parameters!
        for arity in [1usize, 2, 3] {
            let packet_size = 1usize << arity;
            let blowup = 1;
            let n = k << blowup;
            let num_cosets = n / packet_size;
            let count = 3;
            let w_code = encode(&table, blowup);
            let params64: Vec<Vec<F4Poly64>> = (0..count)
                .map(|_| {
                    let t: Vec<F4Poly64> = (0..k).map(|_| F4Poly64::random(&mut rng)).collect();
                    encode(&t, blowup)
                })
                .collect();
            let powers: Vec<F> = (0..count).map(|_| F::random(&mut rng)).collect();
            let mut packed64 = F4Poly64::zero_vec(n * count);
            for c in 0..num_cosets {
                for p in 0..count {
                    for o in 0..packet_size {
                        packed64[(c * count + p) * packet_size + o] =
                            params64[p][c * packet_size + o];
                    }
                }
            }
            let packed128: Vec<F> = packed64.iter().copied().map(EmbedInto::embed).collect();

            // Naive virtual word -> fold_rounds_128
            let mut virtual_word = w_code.clone();
            for i in 0..n {
                for p in 0..count {
                    virtual_word[i] += powers[p] * params64[p][i].embed();
                }
            }
            let expected = fold_rounds_128(&virtual_word, &point[..arity]);
            assert_eq!(
                combine_and_fold_rounds(&w_code, &packed64, &powers, &point[..arity]),
                expected
            );
            assert_eq!(
                combine_and_fold_rounds(&w_code, &packed128, &powers, &point[..arity]),
                expected
            );
        }
    }

    #[test]
    fn transpose_encode_matches_eq_eval_points_and_adjoint() {
        let mut rng = StdRng::seed_from_u64(0xCAFE_BABE);
        for &(log_k, log_blowup) in &[(0usize, 3), (5, 3), (10, 3), (14, 3)] {
            let k = 1usize << log_k;
            let n = k << log_blowup;
            let msg: Vec<F> = (0..k).map(|_| F::random(&mut rng)).collect();
            let cw = encode(&msg, log_blowup);
            let entries: Vec<(usize, F)> = (0..13)
                .map(|i| ((i * 7919 + 17) % n, F::random(&mut rng)))
                .collect();

            let gt_y = transpose_encode_sparse(&entries, log_k, log_blowup);
            assert_eq!(gt_y.len(), k);

            // Adjoint check: <encode(msg), y> == <msg, G^T y>
            let lhs: F = entries.iter().map(|&(idx, w)| cw[idx] * w).sum();
            let rhs = crate::poly::dot(&msg, &gt_y);
            assert_eq!(lhs, rhs, "adjoint mismatch log_k={log_k}");

            // Direct MLE point check on small sizes
            if log_k <= 10 {
                let mut expected = F::zero_vec(k);
                for &(idx, w) in &entries {
                    let pt = eval_point_for_index(idx, log_k);
                    let eq = crate::poly::eq_table(&pt);
                    assert_eq!(cw[idx], crate::poly::dot(&eq, &msg));
                    for (d, &e) in expected.iter_mut().zip(&eq) {
                        *d += w * e;
                    }
                }
                assert_eq!(gt_y, expected);
            }
        }
    }
}
