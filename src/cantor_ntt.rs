//! Native Additive LCH (Cantor-basis) NTT and its exact transpose for `F4Poly*`.
//!
//! Uses the Boolean-Lagrange novel polynomial basis `L_i^(k)(X)` defined recursively by:
//!   `L_0^(0)(X) = 1`
//!   `L_{2i}^(k)(X)   = (1 + X) · L_i^(k-1)(s_1(X))`
//!   `L_{2i+1}^(k)(X) =      X  · L_i^(k-1)(s_1(X))`
//! where `s_1(X) = X² + X` maps `domain_point(2q)` and `domain_point(2q + 1)` both to
//! `domain_point(q)` under our consistent Cantor bases `v_0 = 1, v_i² + v_i = v_{i-1}`.
//!
//! Every evaluation `encode(m, b)[j]` equals the multilinear evaluation `<m, eq(p(j), ·)>`
//! at `p(j) = (domain_point(j), domain_point(j >> 1), ..., domain_point(j >> (k - 1)))`,
//! and every butterfly `[[1+tw, tw], [tw, 1+tw]]` is symmetric, giving a fast exact transpose
//! `G^T y` by running the same butterflies in reverse stage order and summing cosets.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use core::any::TypeId;

use p3_maybe_rayon::prelude::*;

use crate::ChallengeField as F;
use crate::alloc_util::{assume_init_vec, fill_uninit_slice, huge_uninit_vec, write_slice};
use crate::field::BinaryField;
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
    let copy_chunk = k_len.min(8192);
    let mask = k_len - 1;
    if n < 65536 {
        for (chunk_idx, dst) in out_uninit.chunks_exact_mut(copy_chunk).enumerate() {
            let src_off = (chunk_idx * copy_chunk) & mask;
            write_slice(dst, &coeffs[src_off..src_off + copy_chunk]);
        }
    } else {
        out_uninit
            .par_chunks_exact_mut(copy_chunk)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let src_off = (chunk_idx * copy_chunk) & mask;
                write_slice(dst, &coeffs[src_off..src_off + copy_chunk]);
            });
    }
    // SAFETY: Every chunk of `out_uninit` was initialized by `write_slice` above.
    let mut out = unsafe { assume_init_vec(out_uninit) };

    if log_k == 0 {
        return out;
    }

    const TILE_LOG: usize = 13; // 8192 elems = 128 KiB (`F4Poly128`)
    let split = log_k.min(TILE_LOG);
    let steps = odometer_steps::<T>(1, total_log.saturating_sub(1));

    if n < 65536 {
        for s in (split..log_k).rev() {
            let half = 1usize << s;
            let step = half << 1;
            for (q, block) in out.chunks_exact_mut(step).enumerate() {
                let tw = T::domain_point(q << 1);
                let (lo, hi) = block.split_at_mut(half);
                ntt_butterfly_slice(lo, hi, tw);
            }
        }
        let tile_len = 1usize << split;
        for (tile_id, tile) in out.chunks_exact_mut(tile_len).enumerate() {
            ntt_tile_inplace(tile, split, tile_id, &steps);
        }
        return out;
    }

    let num_threads = current_num_threads().max(1);
    for s in (split..log_k).rev() {
        let half = 1usize << s;
        let step = half << 1;
        let split_inner = half >= 4096 && (n / step) < num_threads;
        out.par_chunks_exact_mut(step)
            .enumerate()
            .for_each(|(q, block)| {
                let tw = T::domain_point(q << 1);
                let (lo, hi) = block.split_at_mut(half);
                if split_inner {
                    lo.par_chunks_mut(4096)
                        .zip(hi.par_chunks_mut(4096))
                        .for_each(|(l, h)| ntt_butterfly_slice(l, h, tw));
                } else {
                    ntt_butterfly_slice(lo, hi, tw);
                }
            });
    }

    let tile_len = 1usize << split;
    out.par_chunks_exact_mut(tile_len)
        .enumerate()
        .for_each(|(tile_id, tile)| {
            ntt_tile_inplace(tile, split, tile_id, &steps);
        });

    out
}

/// Multilinear evaluation point `p(j) = (domain_point(j), domain_point(j >> 1), ..., domain_point(j >> (log_k - 1)))`
/// such that `encode(m, log_blowup)[j] == <m, eq(p(j), ·)>` for every `m` of length `1 << log_k`.
///
/// Uses the Cantor subspace map `s_1(x) = x^2 + x` (`domain_point(j >> (l + 1)) = s_1(domain_point(j >> l))`),
/// computing all `log_k` coordinates in `O(log_k)` field operations.
pub(crate) fn eval_point_for_index(index: usize, log_k: usize) -> Vec<F> {
    if log_k == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(log_k);
    let mut cur = F::domain_point(index);
    out.push(cur);
    for _ in 1..log_k {
        cur = cur.square() + cur;
        out.push(cur);
    }
    out
}

/// Transpose of `encode`: given sparse codeword evaluations `(j_r, w_r)` over domain size
/// `n = 1 << (log_k + log_blowup)`, returns `G^T y = ∑ w_r * eq(p(j_r), ·)` of length `1 << log_k`.
#[cfg(test)]
pub(crate) fn transpose_encode_sparse(
    entries: &[(usize, F)],
    log_k: usize,
    log_blowup: usize,
) -> Vec<F> {
    let mut out = F::zero_vec(1usize << log_k);
    transpose_encode_sparse_add_into(entries, &mut out, log_blowup);
    out
}

/// Add `G^T y = ∑ w_r * eq(p(j_r), ·)` directly into `dst` (length `1 << log_k`) without
/// allocating an intermediate output buffer.
pub(crate) fn transpose_encode_sparse_add_into(
    entries: &[(usize, F)],
    dst: &mut [F],
    log_blowup: usize,
) {
    let k_len = dst.len();
    assert!(k_len.is_power_of_two());
    let log_k = k_len.ilog2() as usize;
    let total_log = log_k + log_blowup;
    let n = 1usize << total_log;
    let mut buf = if n >= 131072 {
        let mut buf_uninit = huge_uninit_vec::<F>(n);
        buf_uninit.par_chunks_mut(16384).for_each(|chunk| {
            fill_uninit_slice(chunk, F::ZERO);
        });
        // SAFETY: Every chunk of `buf_uninit` was zero-initialized above.
        unsafe { assume_init_vec(buf_uninit) }
    } else {
        F::zero_vec(n)
    };
    for &(idx, w) in entries {
        debug_assert!(idx < n);
        buf[idx] += w;
    }

    if log_k > 0 {
        const TILE_LOG: usize = 13;
        let split = log_k.min(TILE_LOG);
        let tile_len = 1usize << split;
        let num_tiles = n >> split;
        let mut tile_active = vec![false; num_tiles];
        for &(idx, w) in entries {
            if w != F::ZERO {
                tile_active[idx >> split] = true;
            }
        }
        let steps = odometer_steps::<F>(1, total_log.saturating_sub(1));

        let run_tile = |(tile_id, tile): (usize, &mut [F])| {
            if !tile_active[tile_id] {
                return;
            }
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
        if n >= 65536 && n >= tile_len * 2 {
            buf.par_chunks_exact_mut(tile_len)
                .enumerate()
                .for_each(run_tile);
        } else {
            buf.chunks_exact_mut(tile_len)
                .enumerate()
                .for_each(run_tile);
        }

        let num_threads = current_num_threads().max(1);
        for s in split..log_k {
            let half = 1usize << s;
            let step = half << 1;
            let num_blocks = n >> (s + 1);
            let mut block_active = vec![false; num_blocks];
            for &(idx, w) in entries {
                if w != F::ZERO {
                    block_active[idx >> (s + 1)] = true;
                }
            }
            if n < 65536 {
                for (q, block) in buf.chunks_exact_mut(step).enumerate() {
                    if !block_active[q] {
                        continue;
                    }
                    let tw = F::domain_point(q << 1);
                    let (lo, hi) = block.split_at_mut(half);
                    ntt_butterfly_slice(lo, hi, tw);
                }
            } else {
                let active_blocks = block_active.iter().filter(|&&a| a).count();
                let split_inner = half >= 4096 && active_blocks < num_threads;
                buf.par_chunks_exact_mut(step)
                    .enumerate()
                    .for_each(|(q, block)| {
                        if !block_active[q] {
                            return;
                        }
                        let tw = F::domain_point(q << 1);
                        let (lo, hi) = block.split_at_mut(half);
                        if split_inner {
                            lo.par_chunks_mut(4096)
                                .zip(hi.par_chunks_mut(4096))
                                .for_each(|(l, h)| ntt_butterfly_slice(l, h, tw));
                        } else {
                            ntt_butterfly_slice(lo, hi, tw);
                        }
                    });
            }
        }
    }

    let num_cosets = 1usize << log_blowup;
    let chunk = 4096.min(k_len);
    if k_len >= 32768 {
        dst.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(cid, dst_chunk)| {
                let base = cid * chunk;
                for coset in 0..num_cosets {
                    let src = &buf[coset * k_len + base..coset * k_len + base + dst_chunk.len()];
                    for (d, &s) in dst_chunk.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            });
    } else {
        for coset in 0..num_cosets {
            let src = &buf[coset * k_len..(coset + 1) * k_len];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
    }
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
                let z0 = load_128x4(p);
                let z1 = load_128x4(p.add(4));
                let u = _mm512_shuffle_i64x2::<0x44>(z0, z1);
                let v = _mm512_shuffle_i64x2::<0xee>(z0, z1);
                let tw4 = _mm512_xor_si512(broadcast_128x4(g_tw), tw_delta_s1);
                let diff = _mm512_xor_si512(u, v);
                let new_u = _mm512_xor_si512(u, mul_128x4(diff, tw4));
                let new_v = _mm512_xor_si512(new_u, diff);
                store_128x4(p, _mm512_shuffle_i64x2::<0x44>(new_u, new_v));
                store_128x4(p.add(4), _mm512_shuffle_i64x2::<0xee>(new_u, new_v));
                let qg = (q_base_1 >> 1) + g;
                let tz = qg.trailing_ones() as usize;
                if tz + 1 < steps.len() {
                    g_tw += steps[tz + 1] + v1;
                }
            }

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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{EmbedInto, F4Poly64};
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

            let lhs: F = entries.iter().map(|&(idx, w)| cw[idx] * w).sum();
            let rhs = crate::poly::dot(&msg, &gt_y);
            assert_eq!(lhs, rhs, "adjoint mismatch log_k={log_k}");

            if log_k <= 10 {
                let mut expected = F::zero_vec(k);
                for &(idx, w) in &entries {
                    let pt = eval_point_for_index(idx, log_k);
                    let direct: Vec<F> = (0..log_k).map(|l| F::domain_point(idx >> l)).collect();
                    assert_eq!(pt, direct);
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
