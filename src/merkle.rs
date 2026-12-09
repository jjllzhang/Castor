//! 16-way AVX-512 Keyed BLAKE3 Merkle trees with L1-resident subtree construction and shared multiproofs.

use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{AlignedBuf, slice_assume_init_ref};
use crate::blake3_simd::{
    derive_domain_key, hash_leaves_contiguous, hash_leaves_contiguous_uninit, hash_node_level,
    hash_node_level_uninit, node_key,
};
use crate::field::BinaryField;

pub use crate::blake3_simd::Digest;

/// Default L1-resident subtree height (`1024` leaves = `32 KiB` of leaf digests, `64 KiB` full subtree).
pub(crate) const DEFAULT_SUBTREE_LOG: usize = 10;

#[inline]
pub(crate) fn leaf_key<F: BinaryField>(width: usize) -> [u8; 32] {
    derive_domain_key(b"castor/packet/v2", F::NUM_BYTES, width)
}

#[inline]
pub(crate) fn write_fields<F: BinaryField>(fields: &[F], out: &mut Vec<u8>) {
    out.extend_from_slice(F::as_bytes(fields));
}

#[inline]
pub(crate) fn update_fields<F: BinaryField>(hasher: &mut blake3::Hasher, fields: &[F]) {
    hasher.update(F::as_bytes(fields));
}

/// Complete binary Merkle tree stored as flat L1-built subtrees plus the small top levels.
pub(crate) struct MerkleTree {
    /// Height of each flat subtree (`subtree_size = 1 << subtree_log`).
    subtree_log: usize,
    /// Flat arena of `num_subtrees` blocks, each of size `2 * subtree_size` digests.
    /// Within a block:
    /// - level `d` (`0 <= d <= subtree_log`) sits at `[2*S - (2*S >> d) ..][.. S >> d]`
    /// - subtree root (`d == subtree_log`) sits at `[2*S - 2]`.
    subtrees: AlignedBuf<Digest>,
    /// Levels `subtree_log ..= log_leaves` (index 0 has `num_subtrees` subtree roots,
    /// last has `[root]`).
    top_levels: Vec<Vec<Digest>>,
    log_leaves: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MultiOpening<F> {
    pub values: Vec<F>,
    pub siblings: Vec<Digest>,
    pub cap: Vec<Digest>,
}

impl<F: BinaryField> MultiOpening<F> {
    pub fn values_bytes(&self) -> usize {
        self.values.len() * F::NUM_BYTES
    }

    pub fn authentication_bytes(&self) -> usize {
        (self.siblings.len() + self.cap.len()) * size_of::<Digest>()
    }

    pub(crate) fn write_bytes(&self, out: &mut Vec<u8>) {
        write_fields(&self.values, out);
        out.extend_from_slice(self.siblings.as_flattened());
        out.extend_from_slice(self.cap.as_flattened());
    }
}

/// Main commitment columns in query order, with systematic entries in the witness field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MainOpening<W, E = W> {
    pub systematic: Vec<W>,
    pub parity: Vec<E>,
    pub siblings: Vec<Digest>,
    pub cap: Vec<Digest>,
}

impl<W: BinaryField, E: BinaryField> MainOpening<W, E> {
    pub fn values_bytes(&self) -> usize {
        self.systematic.len() * W::NUM_BYTES + self.parity.len() * E::NUM_BYTES
    }

    pub fn authentication_bytes(&self) -> usize {
        (self.siblings.len() + self.cap.len()) * size_of::<Digest>()
    }

    pub(crate) fn write_bytes(&self, out: &mut Vec<u8>) {
        write_fields(&self.systematic, out);
        write_fields(&self.parity, out);
        out.extend_from_slice(self.siblings.as_flattened());
        out.extend_from_slice(self.cap.as_flattened());
    }
}

/// Build all internal levels `1..=subtree_log` of a single flat subtree block in L1 cache,
/// given that `block[0..subtree_size]` has already been initialized with its leaf digests.
#[inline]
pub(crate) unsafe fn build_subtree_internal(
    nkey: &[u8; 32],
    block: &mut [MaybeUninit<Digest>],
    subtree_size: usize,
) {
    debug_assert_eq!(block.len(), 2 * subtree_size);
    let mut src_off = 0;
    let mut len = subtree_size;
    while len > 1 {
        let next_len = len >> 1;
        let dst_off = src_off + len;
        let (left, right) = block.split_at_mut(dst_off);
        // SAFETY: `left[src_off..src_off + len]` was initialized by leaf hashing or the prior level.
        let children = unsafe { slice_assume_init_ref(&left[src_off..src_off + len]) };
        hash_node_level_uninit(nkey, children, &mut right[..next_len]);
        src_off = dst_off;
        len = next_len;
    }
    block[2 * subtree_size - 1].write([0u8; 32]);
}

/// Hash `subtree_size` contiguous leaves of width `width` into `block[0..subtree_size]` and
/// immediately build all `subtree_log` internal levels in L1 cache, initializing all `2 * subtree_size` slots.
#[inline]
pub(crate) fn hash_and_build_subtree<F: BinaryField>(
    lkey: &[u8; 32],
    nkey: &[u8; 32],
    leaves_data: &[F],
    width: usize,
    block: &mut [MaybeUninit<Digest>],
) {
    let subtree_size = block.len() / 2;
    let leaf_bytes = width * F::NUM_BYTES;
    hash_leaves_contiguous_uninit(
        lkey,
        F::as_bytes(leaves_data),
        leaf_bytes,
        &mut block[..subtree_size],
    );
    // SAFETY: `block[..subtree_size]` was just initialized by `hash_leaves_contiguous_uninit`.
    unsafe {
        build_subtree_internal(nkey, block, subtree_size);
    }
}

impl MerkleTree {
    /// Allocate an uninitialized subtree arena for fused tree construction (`num_leaves` must be a power of 2).
    pub(crate) fn allocate_arena(
        num_leaves: usize,
        subtree_log: usize,
    ) -> (AlignedBuf<MaybeUninit<Digest>>, usize) {
        assert!(num_leaves.is_power_of_two());
        let log_leaves = num_leaves.ilog2() as usize;
        let subtree_log = subtree_log.min(log_leaves);
        let subtrees = AlignedBuf::<MaybeUninit<Digest>>::new_uninit(2 * num_leaves);
        (subtrees, subtree_log)
    }

    /// Finish a `MerkleTree` whose `subtrees` arena has had every subtree block populated.
    ///
    /// # Safety
    /// Every element of `subtrees` must have been initialized (e.g., by `hash_and_build_subtree`).
    pub(crate) unsafe fn finish_from_subtrees(
        subtrees: AlignedBuf<MaybeUninit<Digest>>,
        num_leaves: usize,
        subtree_log: usize,
    ) -> Self {
        let subtrees = unsafe { subtrees.assume_init() };
        let log_leaves = num_leaves.ilog2() as usize;
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let num_subtrees = num_leaves >> subtree_log;
        let root_slot = block_len - 2;
        let nkey = node_key();

        let mut roots = Vec::with_capacity(num_subtrees);
        for block in subtrees.chunks_exact(block_len) {
            roots.push(block[root_slot]);
        }
        let mut top_levels = vec![roots];
        while top_levels.last().unwrap().len() > 1 {
            let prev = top_levels.last().unwrap();
            let mut next = vec![[0u8; 32]; prev.len() / 2];
            if next.len() >= 1024 {
                next.par_chunks_mut(256)
                    .zip(prev.par_chunks(512))
                    .for_each(|(dst, src)| hash_node_level(&nkey, src, dst));
            } else {
                hash_node_level(&nkey, prev, &mut next);
            }
            top_levels.push(next);
        }
        Self {
            subtree_log,
            subtrees,
            top_levels,
            log_leaves,
        }
    }

    pub(crate) fn new<F: BinaryField>(values: &[F], width: usize) -> Self {
        assert_eq!(values.len() % width, 0);
        let num_leaves = values.len() / width;
        assert!(num_leaves.is_power_of_two());
        let (mut subtrees, subtree_log) = Self::allocate_arena(num_leaves, DEFAULT_SUBTREE_LOG);
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let lkey = leaf_key::<F>(width);
        let nkey = node_key();

        if (num_leaves >> subtree_log) >= 4 {
            subtrees
                .par_chunks_exact_mut(block_len)
                .zip(values.par_chunks_exact(subtree_size * width))
                .for_each(|(block, chunk)| {
                    hash_and_build_subtree(&lkey, &nkey, chunk, width, block);
                });
        } else {
            subtrees
                .chunks_exact_mut(block_len)
                .zip(values.chunks_exact(subtree_size * width))
                .for_each(|(block, chunk)| {
                    hash_and_build_subtree(&lkey, &nkey, chunk, width, block);
                });
        }

        // SAFETY: Every subtree block in `subtrees` was fully initialized above.
        unsafe { Self::finish_from_subtrees(subtrees, num_leaves, subtree_log) }
    }

    pub(crate) fn new_split<W: BinaryField, E: BinaryField>(
        systematic: &[W],
        parity: &[E],
        width: usize,
    ) -> Self {
        assert_eq!(systematic.len() % width, 0);
        assert_eq!(parity.len() % width, 0);
        let sys_leaves = systematic.len() / width;
        let par_leaves = parity.len() / width;
        let num_leaves = sys_leaves + par_leaves;
        assert!(num_leaves.is_power_of_two());
        // Subtree size must divide `sys_leaves` so systematic and parity never share a subtree.
        let subtree_log = DEFAULT_SUBTREE_LOG.min(sys_leaves.ilog2() as usize);
        let (mut subtrees, subtree_log) = Self::allocate_arena(num_leaves, subtree_log);
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let sys_key = leaf_key::<W>(width);
        let par_key = leaf_key::<E>(width);
        let nkey = node_key();

        let (sys_arena, par_arena) = subtrees.split_at_mut(2 * sys_leaves);
        sys_arena
            .par_chunks_exact_mut(block_len)
            .zip(systematic.par_chunks_exact(subtree_size * width))
            .for_each(|(block, chunk)| {
                hash_and_build_subtree(&sys_key, &nkey, chunk, width, block);
            });
        par_arena
            .par_chunks_exact_mut(block_len)
            .zip(parity.par_chunks_exact(subtree_size * width))
            .for_each(|(block, chunk)| {
                hash_and_build_subtree(&par_key, &nkey, chunk, width, block);
            });

        // SAFETY: Both systematic and parity subtree arenas were fully initialized above.
        unsafe { Self::finish_from_subtrees(subtrees, num_leaves, subtree_log) }
    }

    #[inline]
    pub(crate) fn root(&self) -> Digest {
        self.top_levels.last().unwrap()[0]
    }

    #[inline]
    fn get(&self, level: usize, index: usize) -> Digest {
        if level < self.subtree_log {
            let shift = self.subtree_log - level;
            let subtree = index >> shift;
            let local = index & ((1 << shift) - 1);
            let block_len = 2usize << self.subtree_log;
            let level_offset = block_len - (block_len >> level);
            self.subtrees[subtree * block_len + level_offset + local]
        } else {
            self.top_levels[level - self.subtree_log][index]
        }
    }

    /// Indices are unique and increasing.
    pub(crate) fn open<F: BinaryField>(
        &self,
        values: &[F],
        width: usize,
        indices: &[usize],
        cap_log: usize,
    ) -> MultiOpening<F> {
        let (siblings, cap) = self.open_path(indices, cap_log);
        let mut out_values = Vec::with_capacity(indices.len() * width);
        for &index in indices {
            let start = index * width;
            out_values.extend_from_slice(&values[start..start + width]);
        }
        MultiOpening {
            values: out_values,
            siblings,
            cap,
        }
    }

    /// Open main columns in natural column order `0..L`.
    pub(crate) fn open_split<W: BinaryField, E: BinaryField>(
        &self,
        systematic: &[W],
        parity: &[E],
        width: usize,
        indices: &[usize],
        cap_log: usize,
    ) -> MainOpening<W, E> {
        let systematic_cols = systematic.len() / width;
        let split = indices.partition_point(|&j| j < systematic_cols);
        let (siblings, cap) = self.open_path(indices, cap_log);

        let mut sys_out = Vec::with_capacity(split * width);
        for &j in &indices[..split] {
            let start = j * width;
            sys_out.extend_from_slice(&systematic[start..start + width]);
        }
        let mut par_out = Vec::with_capacity((indices.len() - split) * width);
        for &j in &indices[split..] {
            let start = (j - systematic_cols) * width;
            par_out.extend_from_slice(&parity[start..start + width]);
        }
        MainOpening {
            systematic: sys_out,
            parity: par_out,
            siblings,
            cap,
        }
    }

    fn open_path(
        &self,
        sorted_leaf_indices: &[usize],
        cap_log: usize,
    ) -> (Vec<Digest>, Vec<Digest>) {
        let stop_level = self.log_leaves - cap_log;
        let mut active = sorted_leaf_indices.to_vec();
        let mut siblings = Vec::new();
        for level in 0..stop_level {
            let mut next = Vec::with_capacity(active.len());
            let mut cursor = 0;
            while cursor < active.len() {
                let index = active[cursor];
                cursor += 1;
                if index & 1 == 0 && active.get(cursor) == Some(&(index + 1)) {
                    cursor += 1;
                } else {
                    siblings.push(self.get(level, index ^ 1));
                }
                next.push(index >> 1);
            }
            active = next;
        }
        let cap = if cap_log == 0 {
            Vec::new()
        } else {
            let cap_len = 1usize << cap_log;
            (0..cap_len).map(|i| self.get(stop_level, i)).collect()
        };
        (siblings, cap)
    }
}

pub(crate) fn verify<F: BinaryField>(
    root: &Digest,
    indices: &[usize],
    opening: &MultiOpening<F>,
    width: usize,
    log_leaves: usize,
    cap_log: usize,
) -> bool {
    if !valid_indices(indices, log_leaves) || opening.values.len() != indices.len() * width {
        return false;
    }
    let lkey = leaf_key::<F>(width);
    let mut digests = vec![[0u8; 32]; indices.len()];
    hash_leaves_contiguous(
        &lkey,
        F::as_bytes(&opening.values),
        width * F::NUM_BYTES,
        &mut digests,
    );
    let active = indices.iter().copied().zip(digests).collect();
    verify_path(
        root,
        active,
        &opening.siblings,
        &opening.cap,
        log_leaves,
        cap_log,
    )
}

pub(crate) fn verify_split<W: BinaryField, E: BinaryField>(
    root: &Digest,
    indices: &[usize],
    opening: &MainOpening<W, E>,
    width: usize,
    systematic_cols: usize,
    log_leaves: usize,
    cap_log: usize,
) -> bool {
    let split = indices.partition_point(|&j| j < systematic_cols);
    if !valid_indices(indices, log_leaves)
        || opening.systematic.len() != split * width
        || opening.parity.len() != (indices.len() - split) * width
    {
        return false;
    }
    let sys_key = leaf_key::<W>(width);
    let par_key = leaf_key::<E>(width);
    let mut digests = vec![[0u8; 32]; indices.len()];
    if split > 0 {
        hash_leaves_contiguous(
            &sys_key,
            W::as_bytes(&opening.systematic),
            width * W::NUM_BYTES,
            &mut digests[..split],
        );
    }
    let par_count = indices.len() - split;
    if par_count > 0 {
        hash_leaves_contiguous(
            &par_key,
            E::as_bytes(&opening.parity),
            width * E::NUM_BYTES,
            &mut digests[split..],
        );
    }
    let active: Vec<(usize, Digest)> = indices.iter().copied().zip(digests).collect();
    verify_path(
        root,
        active,
        &opening.siblings,
        &opening.cap,
        log_leaves,
        cap_log,
    )
}

fn valid_indices(indices: &[usize], log_leaves: usize) -> bool {
    indices.last().is_some_and(|&last| last < 1 << log_leaves)
        && indices.windows(2).all(|pair| pair[0] < pair[1])
}

fn verify_path(
    root: &Digest,
    mut active: Vec<(usize, Digest)>,
    siblings: &[Digest],
    cap: &[Digest],
    log_leaves: usize,
    cap_log: usize,
) -> bool {
    if cap.len() != if cap_log == 0 { 0 } else { 1 << cap_log } {
        return false;
    }
    let nkey = node_key();
    let mut siblings = siblings.iter();
    let mut pair_buf: Vec<Digest> = Vec::with_capacity(active.len() * 2);
    let mut parent_indices: Vec<usize> = Vec::with_capacity(active.len());
    let mut parent_digests: Vec<Digest> = Vec::with_capacity(active.len());

    for _ in 0..log_leaves - cap_log {
        pair_buf.clear();
        parent_indices.clear();
        let mut cursor = 0;
        while cursor < active.len() {
            let (index, digest) = active[cursor];
            cursor += 1;
            let sibling =
                if index & 1 == 0 && cursor < active.len() && active[cursor].0 == index + 1 {
                    let d = active[cursor].1;
                    cursor += 1;
                    d
                } else if let Some(&s) = siblings.next() {
                    s
                } else {
                    return false;
                };
            if index & 1 == 0 {
                pair_buf.push(digest);
                pair_buf.push(sibling);
            } else {
                pair_buf.push(sibling);
                pair_buf.push(digest);
            }
            parent_indices.push(index >> 1);
        }
        parent_digests.resize(parent_indices.len(), [0u8; 32]);
        hash_node_level(&nkey, &pair_buf, &mut parent_digests);
        active.clear();
        active.extend(
            parent_indices
                .iter()
                .copied()
                .zip(parent_digests.iter().copied()),
        );
    }
    if siblings.next().is_some() {
        return false;
    }
    if cap_log == 0 {
        return active == [(0, *root)];
    }
    if active.iter().any(|&(index, digest)| cap[index] != digest) {
        return false;
    }
    let mut level = cap.to_vec();
    while level.len() > 1 {
        let mut next = vec![[0u8; 32]; level.len() / 2];
        hash_node_level(&nkey, &level, &mut next);
        level = next;
    }
    level[0] == *root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F4Poly32, F4Poly64};

    #[test]
    fn opens_every_nonempty_subset_with_or_without_cap() {
        let values: Vec<_> = (0..32u64).map(F4Poly64::from_repr).collect();
        let tree = MerkleTree::new(&values, 4);
        for mask in 1_usize..256 {
            let indices: Vec<_> = (0..8).filter(|i| mask & (1 << i) != 0).collect();
            for cap in 0..=3 {
                let mut proof = tree.open(&values, 4, &indices, cap);
                assert!(verify(&tree.root(), &indices, &proof, 4, 3, cap));
                assert_eq!(proof.values_bytes(), indices.len() * 32);
                let mut bytes = Vec::new();
                proof.write_bytes(&mut bytes);
                assert_eq!(
                    bytes.len(),
                    proof.values_bytes() + proof.authentication_bytes()
                );

                for i in 0..proof.values.len() {
                    let value = proof.values[i];
                    proof.values[i] += F4Poly64::ONE;
                    assert!(!verify(&tree.root(), &indices, &proof, 4, 3, cap));
                    proof.values[i] = value;
                }
                for i in 0..proof.siblings.len() {
                    proof.siblings[i][0] ^= 1;
                    assert!(!verify(&tree.root(), &indices, &proof, 4, 3, cap));
                    proof.siblings[i][0] ^= 1;
                }
                for i in 0..proof.cap.len() {
                    proof.cap[i][0] ^= 1;
                    assert!(!verify(&tree.root(), &indices, &proof, 4, 3, cap));
                    proof.cap[i][0] ^= 1;
                }
            }
        }
    }

    #[test]
    fn split_natural_order_multi_subtree_verification() {
        let cols = 2048;
        let width = 4;
        let sys: Vec<_> = (0..cols * width)
            .map(|i| F4Poly32::from_repr(i as u32 * 37 + 1))
            .collect();
        let par: Vec<_> = (0..3 * cols * width)
            .map(|i| F4Poly64::from_repr(i as u64 * 131 + 5))
            .collect();
        let tree = MerkleTree::new_split(&sys, &par, width);
        let indices: Vec<usize> = (0..4 * cols).step_by(173).collect();
        for cap_log in [0, 2, 4] {
            let opening = tree.open_split(&sys, &par, width, &indices, cap_log);
            assert!(verify_split(
                &tree.root(),
                &indices,
                &opening,
                width,
                cols,
                (4 * cols).ilog2() as usize,
                cap_log,
            ));
            let split = indices.partition_point(|&j| j < cols);
            for (slot, &col) in indices[split..].iter().enumerate() {
                assert_eq!(
                    &opening.parity[slot * width..(slot + 1) * width],
                    &par[(col - cols) * width..(col - cols + 1) * width]
                );
            }
        }
    }
}
