//! Native Additive LCH (Cantor-basis) NTT and its exact transpose for `Poly128` (AVX-512
//! accelerated).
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

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::algebra::fields::Poly128;
use crate::{
    ChallengeField as F,
    algebra::fields::BinaryField,
    buffer::{
        assume_init_vec, fill_uninit_slice, huge_uninit_vec, prefault_uninit_slice, write_slice,
    },
    hash::{HashSpec, TreeDomain},
    protocols::merkle::{DEFAULT_SUBTREE_LOG, MerkleTree, hash_and_build_subtree},
};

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
pub fn encode<T: BinaryField>(coeffs: &[T], log_blowup: usize) -> Vec<T> {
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

    const TILE_LOG: usize = 13; // 8192 elems = 128 KiB (`Poly128`)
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

/// Fused interleaved additive RS encoding and domain-separated Merkle tree construction.
///
/// Directly encodes `row_slices` (`leaf_width` rows of length `k_row = 2^log_k`) with blowup
/// `2^log_blowup` into column-interleaved layout `packed[col * leaf_width + r]` without
/// allocating per-row codewords or performing a separate transpose pass:
/// - The first top pass reads directly from `row_slices` and applies 1 or 2 top NTT layers
///   in-register while writing `packed`.
/// - Subsequent top layers use fused 2-layer AVX-512 butterflies (halving DRAM traffic).
/// - Deep layers (`s < min(log_k, subtree_log)`) execute inside each L2-resident Merkle subtree
///   chunk and immediately hash the subtree while it is still cache-hot.
pub(crate) fn encode_interleaved_and_commit<H: HashSpec>(
    row_slices: &[&[F]],
    log_blowup: usize,
    domain: TreeDomain,
) -> (Vec<F>, MerkleTree<H>) {
    let leaf_width = row_slices.len();
    assert!(leaf_width >= 1);
    let k_row = row_slices[0].len();
    assert!(k_row.is_power_of_two());
    for &r in row_slices {
        assert_eq!(r.len(), k_row);
    }
    let log_k = k_row.ilog2() as usize;
    let total_log = log_k + log_blowup;
    assert!(total_log <= F::BITS, "NTT domain exceeds field dimension");

    let n = k_row << log_blowup;
    let total_elems = n * leaf_width;
    let (mut subtrees, subtree_log) = MerkleTree::<H>::allocate_arena(n, DEFAULT_SUBTREE_LOG);
    let subtree_size = 1usize << subtree_log;
    let subtree_block_len = 2 * subtree_size;
    let level_keys = MerkleTree::<H>::derive_level_keys(domain, subtree_log);

    let split = log_k.min(subtree_log);
    let steps = odometer_steps::<F>(1, total_log.saturating_sub(1));
    let mut packed_uninit = huge_uninit_vec::<F>(total_elems);
    prefault_uninit_slice(&mut packed_uninit);

    // Phase 1: Initialize `packed` and run all top layers `s = log_k - 1` down to `split`.
    if log_k > split {
        let num_cosets = 1usize << log_blowup;
        let coset_elems = k_row * leaf_width;
        let parallel_outer = total_elems >= 65536;
        let num_threads = current_num_threads().max(1);

        let mut next_s_exclusive = log_k;
        if log_k >= split + 2 {
            // Fuse initial interleave copy + top 2 layers `(log_k - 1, log_k - 2)` directly from
            // `row_slices` into `packed_uninit`.
            let quarter = k_row >> 2;
            let q_elems = quarter * leaf_width;
            let chunk_cols = quarter.clamp(1, 512);
            let split_inner =
                parallel_outer && (num_cosets < num_threads) && (quarter > chunk_cols);

            let run_coset = |(coset, dst_coset): (usize, &mut [core::mem::MaybeUninit<F>])| {
                let tw_out = F::domain_point(coset << 1);
                let tw_lo = F::domain_point((2 * coset) << 1);
                let tw_hi = F::domain_point((2 * coset + 1) << 1);
                let (ab, cd) = dst_coset.split_at_mut(2 * q_elems);
                let (q0, q1) = ab.split_at_mut(q_elems);
                let (q2, q3) = cd.split_at_mut(q_elems);

                #[allow(clippy::type_complexity)]
                let do_col_chunk = |(cid, (((d0, d1), d2), d3)): (
                    usize,
                    (
                        (
                            (
                                &mut [core::mem::MaybeUninit<F>],
                                &mut [core::mem::MaybeUninit<F>],
                            ),
                            &mut [core::mem::MaybeUninit<F>],
                        ),
                        &mut [core::mem::MaybeUninit<F>],
                    ),
                )| {
                    let c0 = cid * chunk_cols;
                    let cols_here = d0.len() / leaf_width;
                    let elems_here = cols_here * leaf_width;
                    interleave_rows_into_uninit(d0, row_slices, c0, cols_here);
                    interleave_rows_into_uninit(d1, row_slices, c0 + quarter, cols_here);
                    interleave_rows_into_uninit(d2, row_slices, c0 + 2 * quarter, cols_here);
                    interleave_rows_into_uninit(d3, row_slices, c0 + 3 * quarter, cols_here);
                    // SAFETY: All four chunks were just initialized.
                    let (s0, s1, s2, s3) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(
                                d0.as_mut_ptr().cast::<F>(),
                                elems_here,
                            ),
                            core::slice::from_raw_parts_mut(
                                d1.as_mut_ptr().cast::<F>(),
                                elems_here,
                            ),
                            core::slice::from_raw_parts_mut(
                                d2.as_mut_ptr().cast::<F>(),
                                elems_here,
                            ),
                            core::slice::from_raw_parts_mut(
                                d3.as_mut_ptr().cast::<F>(),
                                elems_here,
                            ),
                        )
                    };
                    ntt_fused2_slices(s0, s1, s2, s3, tw_out, tw_lo, tw_hi);
                };

                let step_elems = chunk_cols * leaf_width;
                if split_inner {
                    q0.par_chunks_mut(step_elems)
                        .zip(q1.par_chunks_mut(step_elems))
                        .zip(q2.par_chunks_mut(step_elems))
                        .zip(q3.par_chunks_mut(step_elems))
                        .enumerate()
                        .for_each(do_col_chunk);
                } else {
                    q0.chunks_mut(step_elems)
                        .zip(q1.chunks_mut(step_elems))
                        .zip(q2.chunks_mut(step_elems))
                        .zip(q3.chunks_mut(step_elems))
                        .enumerate()
                        .for_each(do_col_chunk);
                }
            };

            if parallel_outer {
                packed_uninit
                    .par_chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(run_coset);
            } else {
                packed_uninit
                    .chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(run_coset);
            }
            next_s_exclusive -= 2;
        } else {
            // `log_k == split + 1`: fuse initial interleave copy + top 1 layer (`log_k - 1`).
            let half = k_row >> 1;
            let h_elems = half * leaf_width;
            let chunk_cols = half.clamp(1, 128);
            let split_inner = parallel_outer && (num_cosets < num_threads) && (half > chunk_cols);

            let run_coset = |(coset, dst_coset): (usize, &mut [core::mem::MaybeUninit<F>])| {
                let tw = F::domain_point(coset << 1);
                let (lo_u, hi_u) = dst_coset.split_at_mut(h_elems);
                #[allow(clippy::type_complexity)]
                let do_col_chunk = |(cid, (d0, d1)): (
                    usize,
                    (
                        &mut [core::mem::MaybeUninit<F>],
                        &mut [core::mem::MaybeUninit<F>],
                    ),
                )| {
                    let c0 = cid * chunk_cols;
                    let cols_here = d0.len() / leaf_width;
                    let elems_here = cols_here * leaf_width;
                    interleave_rows_into_uninit(d0, row_slices, c0, cols_here);
                    interleave_rows_into_uninit(d1, row_slices, c0 + half, cols_here);
                    let (s0, s1) = unsafe {
                        (
                            core::slice::from_raw_parts_mut(
                                d0.as_mut_ptr().cast::<F>(),
                                elems_here,
                            ),
                            core::slice::from_raw_parts_mut(
                                d1.as_mut_ptr().cast::<F>(),
                                elems_here,
                            ),
                        )
                    };
                    ntt_butterfly_slice(s0, s1, tw);
                };
                let step_elems = chunk_cols * leaf_width;
                if split_inner {
                    lo_u.par_chunks_mut(step_elems)
                        .zip(hi_u.par_chunks_mut(step_elems))
                        .enumerate()
                        .for_each(do_col_chunk);
                } else {
                    lo_u.chunks_mut(step_elems)
                        .zip(hi_u.chunks_mut(step_elems))
                        .enumerate()
                        .for_each(do_col_chunk);
                }
            };

            if parallel_outer {
                packed_uninit
                    .par_chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(run_coset);
            } else {
                packed_uninit
                    .chunks_exact_mut(coset_elems)
                    .enumerate()
                    .for_each(run_coset);
            }
            next_s_exclusive -= 1;
        }

        // SAFETY: Every element of `packed_uninit` was initialized by the fused first pass above.
        let mut packed = unsafe { assume_init_vec(packed_uninit) };

        // Remaining top layers `next_s_exclusive - 1` down to `split`:
        // fuse 4 layers per DRAM sweep whenever >= 4 top layers remain (halves DRAM traffic vs
        // fused-2), then finish any residual 2-layer / 1-layer sweeps.
        while next_s_exclusive >= split + 4 {
            let s = next_s_exclusive - 1;
            let sixteenth = 1usize << (s - 3);
            let seg_elems = sixteenth * leaf_width;
            let block_elems = 16 * seg_elems;
            let num_blocks = n >> (s + 1);
            let split_inner = parallel_outer && (num_blocks < num_threads) && (seg_elems >= 2048);

            let run_block = |(q, block): (usize, &mut [F])| {
                let mut tw = [F::ZERO; 15];
                tw[0] = F::domain_point(q << 1);
                for j in 0..2 {
                    tw[1 + j] = F::domain_point((2 * q + j) << 1);
                }
                for j in 0..4 {
                    tw[3 + j] = F::domain_point((4 * q + j) << 1);
                }
                for j in 0..8 {
                    tw[7 + j] = F::domain_point((8 * q + j) << 1);
                }
                ntt_fused4_block(block, seg_elems, &tw, split_inner);
            };

            if parallel_outer {
                packed
                    .par_chunks_exact_mut(block_elems)
                    .enumerate()
                    .for_each(run_block);
            } else {
                packed
                    .chunks_exact_mut(block_elems)
                    .enumerate()
                    .for_each(run_block);
            }
            next_s_exclusive -= 4;
        }

        while next_s_exclusive >= split + 2 {
            let s = next_s_exclusive - 1;
            let quarter = 1usize << (s - 1);
            let q_elems = quarter * leaf_width;
            let block_elems = 4 * q_elems;
            let num_blocks = n >> (s + 1);
            let split_inner = parallel_outer && (num_blocks < num_threads) && (q_elems >= 4096);

            let run_block = |(q, block): (usize, &mut [F])| {
                let tw_out = F::domain_point(q << 1);
                let tw_lo = F::domain_point((2 * q) << 1);
                let tw_hi = F::domain_point((2 * q + 1) << 1);
                let (ab, cd) = block.split_at_mut(2 * q_elems);
                let (q0, q1) = ab.split_at_mut(q_elems);
                let (q2, q3) = cd.split_at_mut(q_elems);
                if split_inner {
                    q0.par_chunks_mut(4096)
                        .zip(q1.par_chunks_mut(4096))
                        .zip(q2.par_chunks_mut(4096))
                        .zip(q3.par_chunks_mut(4096))
                        .for_each(|(((a, b), c), d)| {
                            ntt_fused2_slices(a, b, c, d, tw_out, tw_lo, tw_hi);
                        });
                } else {
                    ntt_fused2_slices(q0, q1, q2, q3, tw_out, tw_lo, tw_hi);
                }
            };

            if parallel_outer {
                packed
                    .par_chunks_exact_mut(block_elems)
                    .enumerate()
                    .for_each(run_block);
            } else {
                packed
                    .chunks_exact_mut(block_elems)
                    .enumerate()
                    .for_each(run_block);
            }
            next_s_exclusive -= 2;
        }

        if next_s_exclusive > split {
            let s = split;
            let half = 1usize << s;
            let h_elems = half * leaf_width;
            let block_elems = 2 * h_elems;
            let num_blocks = n >> (s + 1);
            let split_inner = parallel_outer && (num_blocks < num_threads) && (h_elems >= 4096);

            let run_block = |(q, block): (usize, &mut [F])| {
                let tw = F::domain_point(q << 1);
                let (lo, hi) = block.split_at_mut(h_elems);
                if split_inner {
                    lo.par_chunks_mut(4096)
                        .zip(hi.par_chunks_mut(4096))
                        .for_each(|(l, h)| ntt_butterfly_slice(l, h, tw));
                } else {
                    ntt_butterfly_slice(lo, hi, tw);
                }
            };

            if parallel_outer {
                packed
                    .par_chunks_exact_mut(block_elems)
                    .enumerate()
                    .for_each(run_block);
            } else {
                packed
                    .chunks_exact_mut(block_elems)
                    .enumerate()
                    .for_each(run_block);
            }
        }

        // Phase 2: Fused L2-hot deep pass (`s = split - 1` down to `0`) + Merkle subtree hashing.
        let subtree_elems = subtree_size * leaf_width;
        let run_subtree = |(sid, (arena_block, chunk)): (
            usize,
            (&mut [core::mem::MaybeUninit<crate::hash::Digest>], &mut [F]),
        )| {
            ntt_interleaved_tile_inplace(chunk, leaf_width, split, sid, &steps);
            hash_and_build_subtree::<F, H>(
                &level_keys,
                chunk,
                leaf_width,
                (sid * subtree_size) as u64,
                arena_block,
            );
        };

        if (n >> subtree_log) >= 4 {
            subtrees
                .par_chunks_exact_mut(subtree_block_len)
                .zip(packed.par_chunks_exact_mut(subtree_elems))
                .enumerate()
                .for_each(run_subtree);
        } else {
            subtrees
                .chunks_exact_mut(subtree_block_len)
                .zip(packed.chunks_exact_mut(subtree_elems))
                .enumerate()
                .for_each(run_subtree);
        }

        let tree =
            unsafe { MerkleTree::<H>::finish_from_subtrees(subtrees, n, subtree_log, domain) };
        return (packed, tree);
    }

    // Small-table fast path (`log_k <= subtree_log`): interleave copy, all `log_k` NTT stages,
    // and Merkle subtree hashing all fused inside one L2-resident pass per subtree.
    let subtree_elems = subtree_size * leaf_width;
    let tiles_per_subtree = 1usize << (subtree_log - log_k);
    let tile_elems = k_row * leaf_width;

    #[allow(clippy::type_complexity)]
    let run_small_subtree = |(sid, (arena_block, dst_u)): (
        usize,
        (
            &mut [core::mem::MaybeUninit<crate::hash::Digest>],
            &mut [core::mem::MaybeUninit<F>],
        ),
    )| {
        for (local_tile, tile_u) in dst_u.chunks_exact_mut(tile_elems).enumerate() {
            interleave_rows_into_uninit(tile_u, row_slices, 0, k_row);
            let tile = unsafe {
                core::slice::from_raw_parts_mut(tile_u.as_mut_ptr().cast::<F>(), tile_elems)
            };
            if log_k > 0 {
                let tile_id = sid * tiles_per_subtree + local_tile;
                ntt_interleaved_tile_inplace(tile, leaf_width, log_k, tile_id, &steps);
            }
        }
        let chunk =
            unsafe { core::slice::from_raw_parts(dst_u.as_ptr().cast::<F>(), subtree_elems) };
        hash_and_build_subtree::<F, H>(
            &level_keys,
            chunk,
            leaf_width,
            (sid * subtree_size) as u64,
            arena_block,
        );
    };

    if (n >> subtree_log) >= 4 {
        subtrees
            .par_chunks_exact_mut(subtree_block_len)
            .zip(packed_uninit.par_chunks_exact_mut(subtree_elems))
            .enumerate()
            .for_each(run_small_subtree);
    } else {
        subtrees
            .chunks_exact_mut(subtree_block_len)
            .zip(packed_uninit.chunks_exact_mut(subtree_elems))
            .enumerate()
            .for_each(run_small_subtree);
    }

    // SAFETY: Every subtree chunk of `packed_uninit` was initialized above.
    let packed = unsafe { assume_init_vec(packed_uninit) };
    let tree = unsafe { MerkleTree::<H>::finish_from_subtrees(subtrees, n, subtree_log, domain) };
    (packed, tree)
}

#[inline]
fn interleave_rows_into_uninit(
    dst: &mut [core::mem::MaybeUninit<F>],
    row_slices: &[&[F]],
    col_start: usize,
    cols: usize,
) {
    let width = row_slices.len();
    debug_assert_eq!(dst.len(), cols * width);
    for local_c in 0..cols {
        let col = col_start + local_c;
        let off = local_c * width;
        for (r, row) in row_slices.iter().enumerate() {
            dst[off + r].write(row[col]);
        }
    }
}

/// Apply 4 fused Cantor-basis NTT stages `(s, s-1, s-2, s-3)` across 16 contiguous segments
/// (each `seg_elems` elements) of `block` in a single DRAM sweep.
fn ntt_fused4_block(block: &mut [F], seg_elems: usize, tw: &[F; 15], split_inner: bool) {
    debug_assert_eq!(block.len(), 16 * seg_elems);
    let base = block.as_mut_ptr() as usize;
    let chunk = 1024usize.min(seg_elems).max(4);
    let num_chunks = seg_elems.div_ceil(chunk);

    let do_range = |cid: usize| {
        let off = cid * chunk;
        let len = (seg_elems - off).min(chunk);
        unsafe {
            ntt_fused4_range(base as *mut F, seg_elems, off, len, tw);
        }
    };

    if split_inner && num_chunks >= 2 {
        (0..num_chunks).into_par_iter().for_each(do_range);
    } else {
        for cid in 0..num_chunks {
            do_range(cid);
        }
    }
}

#[inline]
unsafe fn ntt_fused4_range(
    base: *mut F,
    seg_elems: usize,
    off: usize,
    len: usize,
    tw: &[F; 15],
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if len >= 4 {
        unsafe {
            avx512_ntt::fused4_range_poly128(base, seg_elems, off, len, tw);
        }
        return;
    }

    for idx in off..off + len {
        let mut v = [F::ZERO; 16];
        for (k, slot) in v.iter_mut().enumerate() {
            *slot = unsafe { *base.add(k * seg_elems + idx) };
        }
        // Stage 0 (stride 8)
        let t0 = tw[0];
        if t0 != F::ZERO {
            for k in 0..8 {
                let d = v[k] + v[k + 8];
                v[k] += t0 * d;
                v[k + 8] = v[k] + d;
            }
        }
        // Stage 1 (stride 4)
        for g in 0..2 {
            let t = tw[1 + g];
            if t != F::ZERO {
                let b = g * 8;
                for k in 0..4 {
                    let d = v[b + k] + v[b + k + 4];
                    v[b + k] += t * d;
                    v[b + k + 4] = v[b + k] + d;
                }
            }
        }
        // Stage 2 (stride 2)
        for g in 0..4 {
            let t = tw[3 + g];
            if t != F::ZERO {
                let b = g * 4;
                for k in 0..2 {
                    let d = v[b + k] + v[b + k + 2];
                    v[b + k] += t * d;
                    v[b + k + 2] = v[b + k] + d;
                }
            }
        }
        // Stage 3 (stride 1)
        for g in 0..8 {
            let t = tw[7 + g];
            if t != F::ZERO {
                let b = g * 2;
                let d = v[b] + v[b + 1];
                v[b] += t * d;
                v[b + 1] = v[b] + d;
            }
        }
        for (k, &val) in v.iter().enumerate() {
            unsafe { *base.add(k * seg_elems + idx) = val };
        }
    }
}

/// Apply 2 fused Cantor-basis NTT stages `(s, s - 1)` across 4 equal-length slices
/// `(q0, q1, q2, q3)` in a single memory pass.
#[inline]
fn ntt_fused2_slices(
    q0: &mut [F],
    q1: &mut [F],
    q2: &mut [F],
    q3: &mut [F],
    tw_out: F,
    tw_lo: F,
    tw_hi: F,
) {
    let len = q0.len();
    debug_assert_eq!(q1.len(), len);
    debug_assert_eq!(q2.len(), len);
    debug_assert_eq!(q3.len(), len);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if len >= 4 {
        unsafe {
            avx512_ntt::fused2_slices_poly128(q0, q1, q2, q3, tw_out, tw_lo, tw_hi);
        }
        return;
    }

    for i in 0..len {
        let mut a = q0[i];
        let mut b = q1[i];
        let mut c = q2[i];
        let mut d = q3[i];
        if tw_out != F::ZERO {
            let d0 = a + c;
            a += tw_out * d0;
            c = a + d0;
            let d1 = b + d;
            b += tw_out * d1;
            d = b + d1;
        }
        if tw_lo != F::ZERO {
            let d2 = a + b;
            a += tw_lo * d2;
            b = a + d2;
        }
        if tw_hi != F::ZERO {
            let d3 = c + d;
            c += tw_hi * d3;
            d = c + d3;
        }
        q0[i] = a;
        q1[i] = b;
        q2[i] = c;
        q3[i] = d;
    }
}

/// Run all `stages` (`stages - 1` down to `0`) in-place on an L2-resident interleaved tile of
/// `1 << stages` columns (each column `leaf_width` elements), fusing pairs of stages to halve
/// in-cache traffic.
fn ntt_interleaved_tile_inplace(
    tile: &mut [F],
    leaf_width: usize,
    stages: usize,
    tile_id: usize,
    steps: &[F],
) {
    let tile_cols = 1usize << stages;
    debug_assert_eq!(tile.len(), tile_cols * leaf_width);
    let mut rem = stages;
    while rem >= 2 {
        let s = rem - 1;
        let quarter = 1usize << (s - 1);
        let q_elems = quarter * leaf_width;
        let block_elems = 4 * q_elems;
        let num_blocks = tile_cols >> (s + 1);
        let q_base = tile_id << (stages - 1 - s);
        let mut tw_out = F::domain_point(q_base << 1);
        for local_q in 0..num_blocks {
            let q = q_base + local_q;
            let tw_lo = F::domain_point((2 * q) << 1);
            let tw_hi = tw_lo + F::cantor_basis(1);
            let blk = local_q * block_elems;
            let (ab, cd) = tile[blk..blk + block_elems].split_at_mut(2 * q_elems);
            let (q0, q1) = ab.split_at_mut(q_elems);
            let (q2, q3) = cd.split_at_mut(q_elems);
            ntt_fused2_slices(q0, q1, q2, q3, tw_out, tw_lo, tw_hi);
            let tz = q.trailing_ones() as usize;
            if tz < steps.len() {
                tw_out += steps[tz];
            }
        }
        rem -= 2;
    }
    if rem == 1 {
        // Remaining single stage `s = 0` (`half = 1`, `step = 2` columns).
        let block_elems = 2 * leaf_width;
        let num_blocks = tile_cols >> 1;
        let q_base = tile_id << (stages - 1);
        let mut tw = F::domain_point(q_base << 1);
        for local_q in 0..num_blocks {
            if tw != F::ZERO {
                let blk = local_q * block_elems;
                let (lo, hi) = tile[blk..blk + block_elems].split_at_mut(leaf_width);
                ntt_butterfly_slice(lo, hi, tw);
            }
            let q = q_base + local_q;
            let tz = q.trailing_ones() as usize;
            if tz < steps.len() {
                tw += steps[tz];
            }
        }
    }
}

/// Multilinear evaluation point `p(j) = (domain_point(j), domain_point(j >> 1), ..., domain_point(j >> (log_k - 1)))`
/// such that `encode(m, log_blowup)[j] == <m, eq(p(j), ·)>` for every `m` of length `1 << log_k`.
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

/// Evaluate `encode(coeffs, _)[index]` directly in `O(coeffs.len())` time without allocating
/// the full codeword (used by the terminal stage verifier of RS-BEEP).
pub(crate) fn eval_at_index(coeffs: &[F], index: usize) -> F {
    let k = coeffs.len();
    debug_assert!(k.is_power_of_two());
    let log_k = k.ilog2() as usize;
    if log_k == 0 {
        return coeffs[0];
    }
    let pt = eval_point_for_index(index, log_k);
    let eq = crate::algebra::multilinear::eq_table(&pt);
    crate::algebra::multilinear::dot(&eq, coeffs)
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

    // When `n` is much larger than `k_len * entries.len()`, evaluating `eq(p(idx))` directly
    // avoids allocating an `O(n)` buffer (crucial when late stages have high blowup `r_i`).
    if entries.len() * 4 < (1usize << log_blowup) && log_k <= 16 {
        let mut pts = Vec::with_capacity(entries.len());
        let mut weights = Vec::with_capacity(entries.len());
        for &(idx, w) in entries {
            if w != F::ZERO {
                pts.push(eval_point_for_index(idx, log_k));
                weights.push(w);
            }
        }
        let refs: Vec<&[F]> = pts.iter().map(Vec::as_slice).collect();
        crate::algebra::multilinear::scale_and_add_eq_tables(dst, F::ONE, &refs, &weights);
        return;
    }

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
    if stages >= 3 && TypeId::of::<T>() == TypeId::of::<Poly128>() {
        let slice = unsafe {
            core::slice::from_raw_parts_mut(tile.as_mut_ptr().cast::<Poly128>(), tile.len())
        };
        let steps128 =
            unsafe { core::slice::from_raw_parts(steps.as_ptr().cast::<Poly128>(), steps.len()) };
        unsafe {
            avx512_ntt::ntt_tile_poly128(slice, stages, tile_id, steps128);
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
    if lo.len() >= 4 && TypeId::of::<T>() == TypeId::of::<Poly128>() {
        unsafe {
            let l = core::slice::from_raw_parts_mut(lo.as_mut_ptr().cast::<Poly128>(), lo.len());
            let h = core::slice::from_raw_parts_mut(hi.as_mut_ptr().cast::<Poly128>(), hi.len());
            let tw128 = *(&raw const tw).cast::<Poly128>();
            avx512_ntt::butterfly_slice_poly128(l, h, tw128);
        }
        return;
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

    use crate::algebra::fields::{BinaryField, Poly128, poly128::avx512 as p128};

    #[inline(always)]
    pub(crate) unsafe fn butterfly_slice_poly128(
        lo: &mut [Poly128],
        hi: &mut [Poly128],
        tw: Poly128,
    ) {
        let (lc, lt) = lo.as_chunks_mut::<4>();
        let (hc, ht) = hi.as_chunks_mut::<4>();
        unsafe {
            let right = p128::broadcast_128x4(tw);
            let right_sum = p128::prep_sum_128x4(right);
            for (l, h) in lc.iter_mut().zip(hc) {
                let a = p128::load_128x4(l.as_ptr());
                let b = p128::load_128x4(h.as_ptr());
                let diff = _mm512_xor_si512(a, b);
                let new_a = _mm512_xor_si512(a, p128::mul_128x4_prepped(diff, right, right_sum));
                let new_b = _mm512_xor_si512(new_a, diff);
                p128::store_128x4(l.as_mut_ptr(), new_a);
                p128::store_128x4(h.as_mut_ptr(), new_b);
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
    pub(crate) unsafe fn fused4_range_poly128(
        base: *mut Poly128,
        seg_elems: usize,
        off: usize,
        len: usize,
        tw: &[Poly128; 15],
    ) {
        let n_vec = len & !3;
        unsafe {
            let mut tv = [_mm512_setzero_si512(); 15];
            let mut ts = [_mm512_setzero_si512(); 15];
            let mut nz = [false; 15];
            for j in 0..15 {
                if tw[j] != Poly128::ZERO {
                    nz[j] = true;
                    tv[j] = p128::broadcast_128x4(tw[j]);
                    ts[j] = p128::prep_sum_128x4(tv[j]);
                }
            }

            let mut i = 0usize;
            while i < n_vec {
                let idx = off + i;
                let mut v = [_mm512_setzero_si512(); 16];
                for (k, slot) in v.iter_mut().enumerate() {
                    *slot = p128::load_128x4(base.add(k * seg_elems + idx));
                }
                if nz[0] {
                    let r = tv[0];
                    let rs = ts[0];
                    for k in 0..8 {
                        let d = _mm512_xor_si512(v[k], v[k + 8]);
                        v[k] = _mm512_xor_si512(v[k], p128::mul_128x4_prepped(d, r, rs));
                        v[k + 8] = _mm512_xor_si512(v[k], d);
                    }
                }
                for g in 0..2 {
                    if nz[1 + g] {
                        let r = tv[1 + g];
                        let rs = ts[1 + g];
                        let b = g * 8;
                        for k in 0..4 {
                            let d = _mm512_xor_si512(v[b + k], v[b + k + 4]);
                            v[b + k] =
                                _mm512_xor_si512(v[b + k], p128::mul_128x4_prepped(d, r, rs));
                            v[b + k + 4] = _mm512_xor_si512(v[b + k], d);
                        }
                    }
                }
                for g in 0..4 {
                    if nz[3 + g] {
                        let r = tv[3 + g];
                        let rs = ts[3 + g];
                        let b = g * 4;
                        for k in 0..2 {
                            let d = _mm512_xor_si512(v[b + k], v[b + k + 2]);
                            v[b + k] =
                                _mm512_xor_si512(v[b + k], p128::mul_128x4_prepped(d, r, rs));
                            v[b + k + 2] = _mm512_xor_si512(v[b + k], d);
                        }
                    }
                }
                for g in 0..8 {
                    if nz[7 + g] {
                        let r = tv[7 + g];
                        let rs = ts[7 + g];
                        let b = g * 2;
                        let d = _mm512_xor_si512(v[b], v[b + 1]);
                        v[b] = _mm512_xor_si512(v[b], p128::mul_128x4_prepped(d, r, rs));
                        v[b + 1] = _mm512_xor_si512(v[b], d);
                    }
                }
                for (k, &val) in v.iter().enumerate() {
                    p128::store_128x4(base.add(k * seg_elems + idx), val);
                }
                i += 4;
            }

            // Scalar tail if `len` is not a multiple of 4.
            for idx in off + n_vec..off + len {
                let mut v = [Poly128::ZERO; 16];
                for (k, slot) in v.iter_mut().enumerate() {
                    *slot = *base.add(k * seg_elems + idx);
                }
                if tw[0] != Poly128::ZERO {
                    for k in 0..8 {
                        let d = v[k] + v[k + 8];
                        v[k] += tw[0] * d;
                        v[k + 8] = v[k] + d;
                    }
                }
                for g in 0..2 {
                    if tw[1 + g] != Poly128::ZERO {
                        let b = g * 8;
                        for k in 0..4 {
                            let d = v[b + k] + v[b + k + 4];
                            v[b + k] += tw[1 + g] * d;
                            v[b + k + 4] = v[b + k] + d;
                        }
                    }
                }
                for g in 0..4 {
                    if tw[3 + g] != Poly128::ZERO {
                        let b = g * 4;
                        for k in 0..2 {
                            let d = v[b + k] + v[b + k + 2];
                            v[b + k] += tw[3 + g] * d;
                            v[b + k + 2] = v[b + k] + d;
                        }
                    }
                }
                for g in 0..8 {
                    if tw[7 + g] != Poly128::ZERO {
                        let b = g * 2;
                        let d = v[b] + v[b + 1];
                        v[b] += tw[7 + g] * d;
                        v[b + 1] = v[b] + d;
                    }
                }
                for (k, &val) in v.iter().enumerate() {
                    *base.add(k * seg_elems + idx) = val;
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn fused2_slices_poly128(
        q0: &mut [Poly128],
        q1: &mut [Poly128],
        q2: &mut [Poly128],
        q3: &mut [Poly128],
        tw_out: Poly128,
        tw_lo: Poly128,
        tw_hi: Poly128,
    ) {
        let len = q0.len();
        let n_vec = len & !3;
        unsafe {
            let has_out = tw_out != Poly128::ZERO;
            let has_lo = tw_lo != Poly128::ZERO;
            let has_hi = tw_hi != Poly128::ZERO;
            let v_out = p128::broadcast_128x4(tw_out);
            let s_out = p128::prep_sum_128x4(v_out);
            let v_lo = p128::broadcast_128x4(tw_lo);
            let s_lo = p128::prep_sum_128x4(v_lo);
            let v_hi = p128::broadcast_128x4(tw_hi);
            let s_hi = p128::prep_sum_128x4(v_hi);

            let p0 = q0.as_mut_ptr();
            let p1 = q1.as_mut_ptr();
            let p2 = q2.as_mut_ptr();
            let p3 = q3.as_mut_ptr();
            let mut i = 0usize;
            while i < n_vec {
                let mut a = p128::load_128x4(p0.add(i));
                let mut b = p128::load_128x4(p1.add(i));
                let mut c = p128::load_128x4(p2.add(i));
                let mut d = p128::load_128x4(p3.add(i));
                if has_out {
                    let d0 = _mm512_xor_si512(a, c);
                    a = _mm512_xor_si512(a, p128::mul_128x4_prepped(d0, v_out, s_out));
                    c = _mm512_xor_si512(a, d0);
                    let d1 = _mm512_xor_si512(b, d);
                    b = _mm512_xor_si512(b, p128::mul_128x4_prepped(d1, v_out, s_out));
                    d = _mm512_xor_si512(b, d1);
                }
                if has_lo {
                    let d2 = _mm512_xor_si512(a, b);
                    a = _mm512_xor_si512(a, p128::mul_128x4_prepped(d2, v_lo, s_lo));
                    b = _mm512_xor_si512(a, d2);
                }
                if has_hi {
                    let d3 = _mm512_xor_si512(c, d);
                    c = _mm512_xor_si512(c, p128::mul_128x4_prepped(d3, v_hi, s_hi));
                    d = _mm512_xor_si512(c, d3);
                }
                p128::store_128x4(p0.add(i), a);
                p128::store_128x4(p1.add(i), b);
                p128::store_128x4(p2.add(i), c);
                p128::store_128x4(p3.add(i), d);
                i += 4;
            }
        }
        for i in n_vec..len {
            let mut a = q0[i];
            let mut b = q1[i];
            let mut c = q2[i];
            let mut d = q3[i];
            if tw_out != Poly128::ZERO {
                let d0 = a + c;
                a += tw_out * d0;
                c = a + d0;
                let d1 = b + d;
                b += tw_out * d1;
                d = b + d1;
            }
            if tw_lo != Poly128::ZERO {
                let d2 = a + b;
                a += tw_lo * d2;
                b = a + d2;
            }
            if tw_hi != Poly128::ZERO {
                let d3 = c + d;
                c += tw_hi * d3;
                d = c + d3;
            }
            q0[i] = a;
            q1[i] = b;
            q2[i] = c;
            q3[i] = d;
        }
    }

    pub(crate) unsafe fn ntt_tile_poly128(
        tile: &mut [Poly128],
        stages: usize,
        tile_id: usize,
        steps: &[Poly128],
    ) {
        let len = tile.len();
        for s in (2..stages).rev() {
            let half = 1usize << s;
            let step = half << 1;
            let num_blocks = len >> (s + 1);
            let q_base = tile_id << (stages - 1 - s);
            let mut tw = Poly128::domain_point(q_base << 1);
            for local_q in 0..num_blocks {
                if tw != Poly128::ZERO {
                    let blk = local_q * step;
                    let (lo, hi) = tile[blk..blk + step].split_at_mut(half);
                    unsafe { butterfly_slice_poly128(lo, hi, tw) };
                }
                let q = q_base + local_q;
                let tz = q.trailing_ones() as usize;
                if tz < steps.len() {
                    tw += steps[tz];
                }
            }
        }

        unsafe {
            let v1 = Poly128::cantor_basis(1);
            let v2 = Poly128::cantor_basis(2);
            let tw_delta_s1 = p128::load_128x4([Poly128::ZERO, Poly128::ZERO, v1, v1].as_ptr());
            let q_base_1 = tile_id << (stages - 2);
            let mut g_tw = Poly128::domain_point(q_base_1 << 1);
            let ptr = tile.as_mut_ptr();
            let num_pairs = len / 8;
            for g in 0..num_pairs {
                let p = ptr.add(g * 8);
                let z0 = p128::load_128x4(p);
                let z1 = p128::load_128x4(p.add(4));
                let u = _mm512_shuffle_i64x2::<0x44>(z0, z1);
                let v = _mm512_shuffle_i64x2::<0xee>(z0, z1);
                let tw4 = _mm512_xor_si512(p128::broadcast_128x4(g_tw), tw_delta_s1);
                let diff = _mm512_xor_si512(u, v);
                let new_u = _mm512_xor_si512(u, p128::mul_128x4(diff, tw4));
                let new_v = _mm512_xor_si512(new_u, diff);
                p128::store_128x4(p, _mm512_shuffle_i64x2::<0x44>(new_u, new_v));
                p128::store_128x4(p.add(4), _mm512_shuffle_i64x2::<0xee>(new_u, new_v));
                let qg = (q_base_1 >> 1) + g;
                let tz = qg.trailing_ones() as usize;
                if tz + 1 < steps.len() {
                    g_tw += steps[tz + 1] + v1;
                }
            }

            let tw_delta_s0 = p128::load_128x4([Poly128::ZERO, v1, v2, v1 + v2].as_ptr());
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
            let idx_inter0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
            let idx_inter1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
            let q_base_0 = tile_id << (stages - 1);
            let mut g_tw0 = Poly128::domain_point(q_base_0 << 1);
            let v12 = v1 + v2;
            for g in 0..num_pairs {
                let p = ptr.add(g * 8);
                let z0 = p128::load_128x4(p);
                let z1 = p128::load_128x4(p.add(4));
                let u = _mm512_permutex2var_epi64(z0, idx_even, z1);
                let v = _mm512_permutex2var_epi64(z0, idx_odd, z1);
                let tw4 = _mm512_xor_si512(p128::broadcast_128x4(g_tw0), tw_delta_s0);
                let diff = _mm512_xor_si512(u, v);
                let new_u = _mm512_xor_si512(u, p128::mul_128x4(diff, tw4));
                let new_v = _mm512_xor_si512(new_u, diff);
                p128::store_128x4(p, _mm512_permutex2var_epi64(new_u, idx_inter0, new_v));
                p128::store_128x4(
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
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn transpose_encode_and_eval_at_index_match_eq_eval_points() {
        let mut rng = StdRng::seed_from_u64(0xCAFE_BABE);
        for &(log_k, log_blowup) in &[(0usize, 3), (4, 8), (5, 3), (10, 3), (14, 3)] {
            let k = 1usize << log_k;
            let n = k << log_blowup;
            let msg: Vec<F> = (0..k).map(|_| F::random(&mut rng)).collect();
            let cw = encode(&msg, log_blowup);
            let entries: Vec<(usize, F)> = (0..13)
                .map(|i| ((i * 7919 + 17) % n, F::random(&mut rng)))
                .collect();

            for &(idx, _) in &entries {
                assert_eq!(
                    eval_at_index(&msg, idx),
                    cw[idx],
                    "eval_at_index log_k={log_k}"
                );
            }

            let gt_y = transpose_encode_sparse(&entries, log_k, log_blowup);
            assert_eq!(gt_y.len(), k);

            let lhs: F = entries.iter().map(|&(idx, w)| cw[idx] * w).sum();
            let rhs = crate::algebra::multilinear::dot(&msg, &gt_y);
            assert_eq!(lhs, rhs, "adjoint mismatch log_k={log_k}");

            if log_k <= 10 {
                let mut expected = F::zero_vec(k);
                for &(idx, w) in &entries {
                    let pt = eval_point_for_index(idx, log_k);
                    let direct: Vec<F> = (0..log_k).map(|l| F::domain_point(idx >> l)).collect();
                    assert_eq!(pt, direct);
                    let eq = crate::algebra::multilinear::eq_table(&pt);
                    assert_eq!(cw[idx], crate::algebra::multilinear::dot(&eq, &msg));
                    for (d, &e) in expected.iter_mut().zip(&eq) {
                        *d += w * e;
                    }
                }
                assert_eq!(gt_y, expected);
            }
        }
    }

    #[test]
    fn fused_interleaved_encode_and_commit_matches_reference() {
        use crate::hash::Blake3Hash;

        let mut rng = StdRng::seed_from_u64(0x1234_ABCD);
        for &(log_k, log_blowup, leaf_width) in &[
            (0usize, 2usize, 4usize),
            (1, 3, 8),
            (5, 3, 8),
            (9, 2, 16),
            (10, 3, 8),
            (11, 2, 8),
            (12, 3, 8),
            (13, 2, 3),
            (12, 2, 24),
            (14, 2, 8),
            (16, 2, 8),
        ] {
            let k_row = 1usize << log_k;
            let n = k_row << log_blowup;
            let rows: Vec<Vec<F>> = (0..leaf_width)
                .map(|_| (0..k_row).map(|_| F::random(&mut rng)).collect())
                .collect();
            let row_refs: Vec<&[F]> = rows.iter().map(Vec::as_slice).collect();
            let domain = TreeDomain::inner_dynamic(0, F::NUM_BYTES, leaf_width);

            let (packed_fused, tree_fused) =
                encode_interleaved_and_commit::<Blake3Hash>(&row_refs, log_blowup, domain);

            // Reference: per-row encode + transpose + MerkleTree::new
            let codewords: Vec<Vec<F>> = row_refs.iter().map(|&r| encode(r, log_blowup)).collect();
            let mut packed_ref = Vec::with_capacity(n * leaf_width);
            for col in 0..n {
                for cw in &codewords {
                    packed_ref.push(cw[col]);
                }
            }
            let tree_ref = MerkleTree::<Blake3Hash>::new(&packed_ref, leaf_width, domain);
            assert_eq!(
                packed_fused, packed_ref,
                "packed mismatch log_k={log_k} blowup={log_blowup} width={leaf_width}"
            );
            assert_eq!(
                tree_fused.root(),
                tree_ref.root(),
                "root mismatch log_k={log_k} blowup={log_blowup} width={leaf_width}"
            );
        }
    }
}
