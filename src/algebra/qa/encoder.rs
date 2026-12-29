//! Systematic binary QA matrix encoder (2-factor L2-tiled QA FFT + fused Merkle commit).

use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use super::{
    fft::{
        forward_transform, inverse_transform, qa_fwd_inner_bytes, qa_fwd_top, qa_inv_inner_bytes,
        qa_inv_top,
    },
    rayon_threads,
};
use crate::{
    algebra::fields::{BinaryField, Poly128},
    buffer::{AlignedBuf, stream_copy_bytes, stream_fence, write_slice},
    hash::{HashSpec, TreeDomain},
    protocols::merkle::{DEFAULT_SUBTREE_LOG, MerkleTree, hash_and_build_subtree},
};

// ============================================================================
// QA Systematic Matrix Encoder (2-Factor Tiled QA FFT + Optional Fused Merkle)
// ============================================================================

/// Choose internal cache-friendly `(tile_cols, num_tiles)` factorization for 2-factor tiled QA encoding.
fn choose_qa_tiling(cols: usize, rows: usize, elem_bytes: usize) -> Option<(usize, usize)> {
    debug_assert!(cols.is_power_of_two() && rows.is_power_of_two());
    let col_bytes = rows * elem_bytes;
    if rows <= 128 && cols >= 4096 && col_bytes <= 2048 {
        let max_tile_bytes = if cols >= (1 << 22) {
            2 * 1024 * 1024
        } else {
            512 * 1024
        };
        let target_tile_cols = (max_tile_bytes / col_bytes).max(16).next_power_of_two();
        let mut tile_cols = target_tile_cols.min(cols / 4);
        // Ensure enough stripes (`tile_cols / 4 >= 64`) for multi-threaded Stage 2 load balance.
        while tile_cols / 4 < 64 && tile_cols * 2 <= cols / 4 {
            tile_cols *= 2;
        }
        let num_tiles = cols / tile_cols;
        if tile_cols >= 4 && num_tiles >= 2 {
            return Some((tile_cols, num_tiles));
        }
    }
    None
}

/// Process a single mirror stripe `(s, sp)` in Stage 2: forward upper QA layers, top `mul_omega`,
/// pointwise spectral multiply, inverse top `mul_omega`, inverse upper QA layers, and scatter.
///
/// When `r_strip < rows`, processes disjoint row strips `r0..r0+r_strip` inside an L2-resident
/// scratch buffer `sub_stripe` (and `sub_out` when `c > 2`), eliminating L3 cache thrashing on
/// large codewords (`N >= 2^28`) across high core counts.
///
/// Scales the final parity block (the only block when `c = 2`) in place to avoid an extra copy.
#[allow(clippy::too_many_arguments)]
unsafe fn process_stage2_mirror_stripe(
    stripe: &mut [Poly128],
    sub_stripe: &mut [Poly128],
    out_stripe: &mut [Poly128],
    par_base: *mut Poly128,
    spectra: &[Poly128],
    cols: usize,
    rows: usize,
    r_strip: usize,
    parity_blocks: usize,
    tile_cols: usize,
    half_t: usize,
    num_tiles: usize,
    b: usize,
    s: usize,
    sp: usize,
    use_nt_parity: bool,
) {
    let half_n = cols >> 1;
    let block_elems = cols * rows;
    let stripe_cols = 4 * num_tiles;
    let strip_col_bytes = r_strip * Poly128::NUM_BYTES;

    let mut r0 = 0usize;
    while r0 < rows {
        let work_buf: &mut [Poly128] = if r_strip == rows {
            stripe
        } else {
            // Gather `r_strip` rows per column into contiguous L2-resident `sub_stripe`.
            let src_base = stripe.as_ptr();
            let dst_base = sub_stripe.as_mut_ptr();
            for c in 0..stripe_cols {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src_base.add(c * rows + r0),
                        dst_base.add(c * r_strip),
                        r_strip,
                    );
                }
            }
            sub_stripe
        };

        qa_fwd_inner_bytes(
            Poly128::as_bytes_mut(work_buf),
            stripe_cols,
            strip_col_bytes,
            3,
            2 + b,
        );
        qa_fwd_top(work_buf, r_strip);

        for blk in 0..parity_blocks {
            let spec_blk = &spectra[blk * cols..(blk + 1) * cols];
            let target: &mut [Poly128] = if blk + 1 < parity_blocks {
                for t in 0..num_tiles {
                    let base_freq = t * half_t;
                    let o0 = (2 * t) * r_strip;
                    let o1 = (2 * t + 1) * r_strip;
                    let o2 = (2 * num_tiles + 2 * t) * r_strip;
                    let o3 = (2 * num_tiles + 2 * t + 1) * r_strip;
                    Poly128::scale_slice(
                        &work_buf[o0..o0 + r_strip],
                        &mut out_stripe[o0..o0 + r_strip],
                        spec_blk[base_freq + s],
                    );
                    Poly128::scale_slice(
                        &work_buf[o1..o1 + r_strip],
                        &mut out_stripe[o1..o1 + r_strip],
                        spec_blk[base_freq + sp],
                    );
                    Poly128::scale_slice(
                        &work_buf[o2..o2 + r_strip],
                        &mut out_stripe[o2..o2 + r_strip],
                        spec_blk[half_n + base_freq + s],
                    );
                    Poly128::scale_slice(
                        &work_buf[o3..o3 + r_strip],
                        &mut out_stripe[o3..o3 + r_strip],
                        spec_blk[half_n + base_freq + sp],
                    );
                }
                out_stripe
            } else {
                for t in 0..num_tiles {
                    let base_freq = t * half_t;
                    let o0 = (2 * t) * r_strip;
                    let o1 = (2 * t + 1) * r_strip;
                    let o2 = (2 * num_tiles + 2 * t) * r_strip;
                    let o3 = (2 * num_tiles + 2 * t + 1) * r_strip;
                    Poly128::scale_slice_inplace(
                        &mut work_buf[o0..o0 + r_strip],
                        spec_blk[base_freq + s],
                    );
                    Poly128::scale_slice_inplace(
                        &mut work_buf[o1..o1 + r_strip],
                        spec_blk[base_freq + sp],
                    );
                    Poly128::scale_slice_inplace(
                        &mut work_buf[o2..o2 + r_strip],
                        spec_blk[half_n + base_freq + s],
                    );
                    Poly128::scale_slice_inplace(
                        &mut work_buf[o3..o3 + r_strip],
                        spec_blk[half_n + base_freq + sp],
                    );
                }
                work_buf
            };

            qa_inv_top(target, r_strip);
            qa_inv_inner_bytes(
                Poly128::as_bytes_mut(target),
                stripe_cols,
                strip_col_bytes,
                2 + b,
                3,
            );
            let dst_block = unsafe { par_base.add(blk * block_elems) };
            unsafe {
                scatter_mirror_stripe_to_natural(
                    target,
                    dst_block,
                    rows,
                    r0,
                    r_strip,
                    tile_cols,
                    half_t,
                    num_tiles,
                    s,
                    sp,
                    use_nt_parity,
                );
            }
        }
        r0 += r_strip;
    }
}

/// Systematic binary QA matrix encoder over `Poly128`.
pub struct QaEncoder {
    log_cols: usize,
    log_inv_rate: usize,
    /// Public spectral multipliers `a_2, ..., a_c` (length `(c - 1) * k`).
    spectra: Vec<Poly128>,
}

impl QaEncoder {
    pub fn new(log_cols: usize, log_inv_rate: usize, spectra: Vec<Poly128>) -> Self {
        let cols = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        assert_eq!(spectra.len(), (inv_rate - 1) * cols);
        Self {
            log_cols,
            log_inv_rate,
            spectra,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        1usize << self.log_cols
    }

    #[inline]
    pub fn inv_rate(&self) -> usize {
        1usize << self.log_inv_rate
    }

    #[inline]
    pub fn spectra(&self) -> &[Poly128] {
        &self.spectra
    }

    /// Encode a single row of length `k` into `c * k` elements `(v, u_2, ..., u_c)`.
    pub fn encode_row(&self, row: &[Poly128]) -> Vec<Poly128> {
        let cols = self.cols();
        let inv_rate = self.inv_rate();
        assert_eq!(row.len(), cols);
        let mut out = Poly128::zero_vec(inv_rate * cols);
        out[..cols].copy_from_slice(row);

        let mut spec = row.to_vec();
        forward_transform(&mut spec, 1);

        for b in 0..inv_rate - 1 {
            let mults = &self.spectra[b * cols..(b + 1) * cols];
            let dst = &mut out[(b + 1) * cols..(b + 2) * cols];
            crate::algebra::fields::poly128::mul_slice_poly128(&spec, mults, dst);
            inverse_transform(dst, 1);
        }
        out
    }

    /// Pure online matrix encoding (no Merkle hashing, used by code encoding benchmarks).
    ///
    /// Input `witness` is column-interleaved `[col][row]` (`cols * rows` elements).
    /// Returns parity blocks `u_2, ..., u_c` in natural column order (`(c - 1) * cols * rows`).
    pub fn encode_parity(&self, witness: &[Poly128], rows: usize) -> AlignedBuf<Poly128> {
        let cols = self.cols();
        assert_eq!(witness.len(), cols * rows);
        if let Some((tile_cols, num_tiles)) = choose_qa_tiling(cols, rows, Poly128::NUM_BYTES) {
            self.encode_tiled_parity_only(witness, rows, tile_cols, num_tiles)
        } else {
            self.encode_row_blocked_parity_only(witness, rows)
        }
    }

    /// Encode witness into natural-order parity blocks AND build the domain-separated natural-order
    /// Merkle tree using hash `H`.
    pub(crate) fn encode_and_commit<H: HashSpec>(
        &self,
        witness: &[Poly128],
        rows: usize,
        domain: TreeDomain,
    ) -> (AlignedBuf<Poly128>, MerkleTree<H>) {
        let cols = self.cols();
        assert_eq!(witness.len(), cols * rows);
        if let Some((tile_cols, num_tiles)) = choose_qa_tiling(cols, rows, Poly128::NUM_BYTES) {
            self.encode_and_commit_tiled::<H>(witness, rows, tile_cols, num_tiles, domain)
        } else {
            let parity = self.encode_row_blocked_parity_only(witness, rows);
            let tree = MerkleTree::<H>::new_split(witness, &parity, rows, domain);
            (parity, tree)
        }
    }

    /// Shared Stage 2 for 2-factor tiled QA encoding: parallel mirror-stripe upper transform,
    /// spectral multiply, inverse upper transform, and scatter into natural parity tiles.
    #[allow(clippy::too_many_arguments)]
    fn run_tiled_stage2(
        &self,
        work: &mut [Poly128],
        parity: &mut [MaybeUninit<Poly128>],
        rows: usize,
        tile_cols: usize,
        num_tiles: usize,
        use_nt_parity: bool,
    ) {
        let cols = self.cols();
        let parity_blocks = self.inv_rate() - 1;
        let b = num_tiles.ilog2() as usize;
        let half_t = tile_cols >> 1;
        let num_stripes = half_t >> 1;
        let stripe_cols = 4 * num_tiles;
        let stripe_elems = stripe_cols * rows;
        let parity_ptr = parity.as_mut_ptr().cast::<Poly128>() as usize;
        let spectra = &self.spectra;
        let stripe_chunk = (num_stripes / (rayon_threads().max(1) * 2)).max(1);

        // Choose row-strip height so Stage 2's per-thread working set (`sub_stripe` plus optional
        // `out_stripe` when `c > 2`) stays within each core's L2/L3 share, preventing cross-core
        // L3 thrashing at high thread counts while keeping 64-byte (`4 Poly128`) alignment for
        // AVX-512 non-temporal streaming scatter.
        let threads = rayon_threads().max(1);
        let per_thread_budget = (16 * 1024 * 1024 / threads).clamp(512 * 1024, 8 * 1024 * 1024);
        let buf_count = if parity_blocks > 1 { 2 } else { 1 };
        let max_buf_bytes = per_thread_budget / buf_count;
        let stripe_bytes = stripe_elems * Poly128::NUM_BYTES;
        let r_strip = if stripe_bytes > max_buf_bytes && rows >= 8 {
            let target_rows = (max_buf_bytes / (stripe_cols * Poly128::NUM_BYTES)).max(4);
            let pow2 = (1usize << target_rows.ilog2()).clamp(4, rows);
            if rows.is_multiple_of(pow2) {
                pow2
            } else {
                rows
            }
        } else {
            rows
        };
        let strip_elems = stripe_cols * r_strip;

        work.par_chunks_mut(stripe_chunk * stripe_elems)
            .enumerate()
            .for_each(|(task, work_group)| {
                let p_base_idx = task * stripe_chunk;
                let mut sub_stripe = if r_strip < rows {
                    AlignedBuf::<Poly128>::new_zeroed(strip_elems)
                } else {
                    AlignedBuf::<Poly128>::new_zeroed(0)
                };
                let mut out_stripe = if parity_blocks > 1 {
                    AlignedBuf::<Poly128>::new_zeroed(strip_elems)
                } else {
                    AlignedBuf::<Poly128>::new_zeroed(0)
                };
                let par_base = parity_ptr as *mut Poly128;
                for (local_p, stripe) in work_group.chunks_exact_mut(stripe_elems).enumerate() {
                    let p = p_base_idx + local_p;
                    let s = p;
                    let sp = half_t - 1 - p;
                    unsafe {
                        process_stage2_mirror_stripe(
                            stripe,
                            &mut sub_stripe,
                            &mut out_stripe,
                            par_base,
                            spectra,
                            cols,
                            rows,
                            r_strip,
                            parity_blocks,
                            tile_cols,
                            half_t,
                            num_tiles,
                            b,
                            s,
                            sp,
                            use_nt_parity,
                        );
                    }
                }
                if use_nt_parity {
                    stream_fence();
                }
            });
    }

    /// Pure 2-factor tiled QA parity encoding without Merkle hashing.
    pub(super) fn encode_tiled_parity_only(
        &self,
        witness: &[Poly128],
        rows: usize,
        tile_cols: usize,
        num_tiles: usize,
    ) -> AlignedBuf<Poly128> {
        let cols = self.cols();
        let parity_blocks = self.inv_rate() - 1;
        let a = tile_cols.ilog2() as usize;
        let half_t = tile_cols >> 1;
        let col_bytes = rows * Poly128::NUM_BYTES;
        let tile_elems = tile_cols * rows;
        let block_elems = cols * rows;
        let total_parity_elems = parity_blocks * block_elems;

        let use_nt_work = block_elems * Poly128::NUM_BYTES >= 16 * 1024 * 1024;
        let use_nt_parity = total_parity_elems * Poly128::NUM_BYTES >= 16 * 1024 * 1024;
        let mut work = AlignedBuf::<MaybeUninit<Poly128>>::new_uninit(block_elems);
        let mut parity = AlignedBuf::<MaybeUninit<Poly128>>::new_uninit(total_parity_elems);
        work.prefault_parallel();
        parity.prefault_parallel();

        // Stage 1: per tile, run inner pure-XOR layers 2..=a and scatter into mirror stripes.
        {
            let work_ptr = work.as_mut_ptr().cast::<Poly128>() as usize;
            let tile_chunk = (num_tiles / (rayon_threads().max(1) * 2)).max(1);
            witness
                .par_chunks(tile_chunk * tile_elems)
                .enumerate()
                .for_each(|(task, wit_group)| {
                    let t_base = task * tile_chunk;
                    let mut tile_buf = AlignedBuf::<Poly128>::new_zeroed(tile_elems);
                    let w_base = work_ptr as *mut Poly128;
                    for (local_t, src_tile) in wit_group.chunks_exact(tile_elems).enumerate() {
                        let t = t_base + local_t;
                        tile_buf.copy_from_slice(src_tile);
                        qa_fwd_inner_bytes(
                            Poly128::as_bytes_mut(&mut tile_buf),
                            tile_cols,
                            col_bytes,
                            2,
                            a,
                        );
                        unsafe {
                            scatter_tile_to_mirror_stripes(
                                &tile_buf,
                                w_base,
                                rows,
                                half_t,
                                num_tiles,
                                t,
                                use_nt_work,
                            );
                        }
                    }
                    if use_nt_work {
                        stream_fence();
                    }
                });
        }

        let mut work = unsafe { work.assume_init() };
        self.run_tiled_stage2(
            &mut work,
            &mut parity,
            rows,
            tile_cols,
            num_tiles,
            use_nt_parity,
        );
        drop(work);
        let mut parity = unsafe { parity.assume_init() };

        // Stage 3: per natural parity tile `(blk, t)`, run inverse inner layers `a..=2`.
        parity.par_chunks_exact_mut(tile_elems).for_each(|tile| {
            qa_inv_inner_bytes(Poly128::as_bytes_mut(tile), tile_cols, col_bytes, a, 2);
        });
        parity
    }

    /// Fused 2-factor tiled QA encoding + natural-order domain-separated Merkle tree construction.
    pub(super) fn encode_and_commit_tiled<H: HashSpec>(
        &self,
        witness: &[Poly128],
        rows: usize,
        tile_cols: usize,
        num_tiles: usize,
        domain: TreeDomain,
    ) -> (AlignedBuf<Poly128>, MerkleTree<H>) {
        let cols = self.cols();
        let inv_rate = self.inv_rate();
        let parity_blocks = inv_rate - 1;
        let a = tile_cols.ilog2() as usize;
        let half_t = tile_cols >> 1;
        let col_bytes = rows * Poly128::NUM_BYTES;
        let tile_elems = tile_cols * rows;
        let block_elems = cols * rows;
        let total_parity_elems = parity_blocks * block_elems;
        let total_leaves = inv_rate * cols;

        let subtree_log = DEFAULT_SUBTREE_LOG
            .min(tile_cols.ilog2() as usize)
            .min(cols.ilog2() as usize);
        let (mut subtrees, subtree_log) =
            MerkleTree::<H>::allocate_arena(total_leaves, subtree_log);
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let tile_digests = 2 * tile_cols;
        let sub_elems = subtree_size * rows;
        let level_keys = MerkleTree::<H>::derive_level_keys(domain, subtree_log);

        let use_nt_work = block_elems * Poly128::NUM_BYTES >= 16 * 1024 * 1024;
        let use_nt_parity = total_parity_elems * Poly128::NUM_BYTES >= 16 * 1024 * 1024;
        let mut work = AlignedBuf::<MaybeUninit<Poly128>>::new_uninit(block_elems);
        let mut parity = AlignedBuf::<MaybeUninit<Poly128>>::new_uninit(total_parity_elems);
        work.prefault_parallel();
        parity.prefault_parallel();

        // Stage 1: FUSED systematic Merkle subtree hashing + QA inner layers + mirror scatter.
        {
            let sys_arena = &mut subtrees[..2 * cols];
            let work_ptr = work.as_mut_ptr().cast::<Poly128>() as usize;
            let tile_chunk = (num_tiles / (rayon_threads().max(1) * 2)).max(1);
            let subs_per_tile = tile_cols / subtree_size;
            sys_arena
                .par_chunks_mut(tile_chunk * tile_digests)
                .zip(witness.par_chunks(tile_chunk * tile_elems))
                .enumerate()
                .for_each(|(task, (arena_group, wit_group))| {
                    let t_base = task * tile_chunk;
                    let mut tile_buf = AlignedBuf::<Poly128>::new_zeroed(tile_elems);
                    let w_base = work_ptr as *mut Poly128;
                    for (local_t, (arena_slice, src_tile)) in arena_group
                        .chunks_exact_mut(tile_digests)
                        .zip(wit_group.chunks_exact(tile_elems))
                        .enumerate()
                    {
                        let t = t_base + local_t;
                        let base_sub = t * subs_per_tile;
                        for (s_idx, (sub_block, leaf_chunk)) in arena_slice
                            .chunks_exact_mut(block_len)
                            .zip(src_tile.chunks_exact(sub_elems))
                            .enumerate()
                        {
                            let base_leaf = ((base_sub + s_idx) * subtree_size) as u64;
                            hash_and_build_subtree::<Poly128, H>(
                                &level_keys,
                                leaf_chunk,
                                rows,
                                base_leaf,
                                sub_block,
                            );
                        }
                        tile_buf.copy_from_slice(src_tile);
                        qa_fwd_inner_bytes(
                            Poly128::as_bytes_mut(&mut tile_buf),
                            tile_cols,
                            col_bytes,
                            2,
                            a,
                        );
                        unsafe {
                            scatter_tile_to_mirror_stripes(
                                &tile_buf,
                                w_base,
                                rows,
                                half_t,
                                num_tiles,
                                t,
                                use_nt_work,
                            );
                        }
                    }
                    if use_nt_work {
                        stream_fence();
                    }
                });
        }

        let mut work = unsafe { work.assume_init() };
        self.run_tiled_stage2(
            &mut work,
            &mut parity,
            rows,
            tile_cols,
            num_tiles,
            use_nt_parity,
        );
        drop(work);
        let mut parity = unsafe { parity.assume_init() };

        // Stage 3: FUSED QA inverse inner layers + natural-order parity Merkle subtrees.
        {
            let par_arena = &mut subtrees[2 * cols..];
            parity
                .par_chunks_exact_mut(tile_elems)
                .zip(par_arena.par_chunks_exact_mut(tile_digests))
                .enumerate()
                .for_each(|(global_t, (tile, arena_slice))| {
                    qa_inv_inner_bytes(Poly128::as_bytes_mut(tile), tile_cols, col_bytes, a, 2);
                    let leaf_base_tile = cols + global_t * tile_cols;
                    for (s_idx, (sub_block, leaf_chunk)) in arena_slice
                        .chunks_exact_mut(block_len)
                        .zip(tile.chunks_exact(sub_elems))
                        .enumerate()
                    {
                        let base_leaf = (leaf_base_tile + s_idx * subtree_size) as u64;
                        hash_and_build_subtree::<Poly128, H>(
                            &level_keys,
                            leaf_chunk,
                            rows,
                            base_leaf,
                            sub_block,
                        );
                    }
                });
        }

        let tree = unsafe {
            MerkleTree::<H>::finish_from_subtrees(subtrees, total_leaves, subtree_log, domain)
        };
        (parity, tree)
    }

    /// Direct / row-blocked QA parity encoding for small or tall matrices.
    fn encode_row_blocked_parity_only(
        &self,
        witness: &[Poly128],
        rows: usize,
    ) -> AlignedBuf<Poly128> {
        let cols = self.cols();
        let inv_rate = self.inv_rate();
        let parity_blocks = inv_rate - 1;
        let block_elems = cols * rows;
        let total_parity_elems = parity_blocks * block_elems;
        let mut parity = AlignedBuf::<MaybeUninit<Poly128>>::new_uninit(total_parity_elems);

        let min_r = 8usize;
        let max_r_l2 = (512 * 1024 / (cols * Poly128::NUM_BYTES).max(1)).max(min_r);
        let use_row_blocking = rows >= 2 * min_r && cols * rows * Poly128::NUM_BYTES > 512 * 1024;

        if use_row_blocking {
            let r_blk = (1usize << max_r_l2.ilog2()).min(rows).max(min_r);
            let num_strips = rows / r_blk;
            let parity_ptr = parity.as_mut_ptr().cast::<Poly128>() as usize;
            let spectra = &self.spectra;
            let num_threads = rayon_threads().max(1);
            let strip_chunk = (num_strips / (num_threads * 2)).max(1);
            let num_tasks = num_strips.div_ceil(strip_chunk);
            (0..num_tasks).into_par_iter().for_each(|task| {
                let s_start = task * strip_chunk;
                let s_end = (s_start + strip_chunk).min(num_strips);
                let strip_elems = cols * r_blk;
                let mut fwd = Poly128::zero_vec(strip_elems);
                let mut inv = Poly128::zero_vec(strip_elems);
                let p_base = parity_ptr as *mut Poly128;

                for strip in s_start..s_end {
                    let row_off = strip * r_blk;
                    for c in 0..cols {
                        let src = &witness[c * rows + row_off..c * rows + row_off + r_blk];
                        fwd[c * r_blk..(c + 1) * r_blk].copy_from_slice(src);
                    }
                    forward_transform(&mut fwd, r_blk);

                    for blk in 0..parity_blocks {
                        let mults = &spectra[blk * cols..(blk + 1) * cols];
                        for (c, &m) in mults.iter().enumerate() {
                            let off = c * r_blk;
                            Poly128::scale_slice(
                                &fwd[off..off + r_blk],
                                &mut inv[off..off + r_blk],
                                m,
                            );
                        }
                        inverse_transform(&mut inv, r_blk);
                        let block_ptr = unsafe { p_base.add(blk * block_elems) };
                        for c in 0..cols {
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    inv.as_ptr().add(c * r_blk),
                                    block_ptr.add(c * rows + row_off),
                                    r_blk,
                                );
                            }
                        }
                    }
                }
            });
        } else {
            let mut fwd = witness.to_vec();
            forward_transform(&mut fwd, rows);
            let mut buf = Poly128::zero_vec(block_elems);
            for blk in 0..parity_blocks {
                let mults = &self.spectra[blk * cols..(blk + 1) * cols];
                for (c, &m) in mults.iter().enumerate() {
                    let off = c * rows;
                    Poly128::scale_slice(&fwd[off..off + rows], &mut buf[off..off + rows], m);
                }
                inverse_transform(&mut buf, rows);
                write_slice(
                    &mut parity[blk * block_elems..(blk + 1) * block_elems],
                    &buf,
                );
            }
        }

        unsafe { parity.assume_init() }
    }
}

/// Scatter tile `t` (`tile_cols = 2 * half_t` columns) into `half_t / 2` mirror-pair stripes:
/// stripe `p` receives `[a_t[s], a_t[s'], b_t[s], b_t[s']]` at offset `4 * t .. 4 * t + 4`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_tile_to_mirror_stripes(
    tile: &[Poly128],
    work_base: *mut Poly128,
    rows: usize,
    half_t: usize,
    num_tiles: usize,
    t: usize,
    non_temporal: bool,
) {
    let num_stripes = half_t >> 1;
    let stripe_elems = 4 * num_tiles * rows;
    let col_bytes = rows * Poly128::NUM_BYTES;
    let src = tile.as_ptr();
    for p in 0..num_stripes {
        let s = p;
        let sp = half_t - 1 - p;
        let dst_stripe = unsafe { work_base.add(p * stripe_elems + (4 * t) * rows) };
        let src_cols = [s, sp, half_t + s, half_t + sp];
        for (slot, &col) in src_cols.iter().enumerate() {
            unsafe {
                let src_p = src.add(col * rows);
                let dst_p = dst_stripe.add(slot * rows);
                if non_temporal {
                    stream_copy_bytes(src_p.cast::<u8>(), dst_p.cast::<u8>(), col_bytes);
                } else {
                    core::ptr::copy_nonoverlapping(src_p, dst_p, rows);
                }
            }
        }
    }
}

/// Scatter mirror stripe `(s, sp)` (`4 * num_tiles` columns, `r_strip` rows starting at `r0`)
/// back into natural column order.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_mirror_stripe_to_natural(
    stripe: &[Poly128],
    natural_block_base: *mut Poly128,
    rows: usize,
    r0: usize,
    r_strip: usize,
    tile_cols: usize,
    half_t: usize,
    num_tiles: usize,
    s: usize,
    sp: usize,
    non_temporal: bool,
) {
    let strip_bytes = r_strip * Poly128::NUM_BYTES;
    let src = stripe.as_ptr();
    let dst_offsets = [s, sp, half_t + s, half_t + sp];
    for t in 0..num_tiles {
        let tile_dst = unsafe { natural_block_base.add(t * tile_cols * rows + r0) };
        let tile_src = unsafe { src.add(4 * t * r_strip) };
        for (slot, &col_off) in dst_offsets.iter().enumerate() {
            unsafe {
                let src_p = tile_src.add(slot * r_strip);
                let dst_p = tile_dst.add(col_off * rows);
                if non_temporal {
                    stream_copy_bytes(src_p.cast::<u8>(), dst_p.cast::<u8>(), strip_bytes);
                } else {
                    core::ptr::copy_nonoverlapping(src_p, dst_p, r_strip);
                }
            }
        }
    }
}
