//! Domain-separated Merkle trees generic over `HashSpec` (`BLAKE3` default, `SHA-256` optional)
//! with L1-resident subtree construction and shared multiproofs (§5.3).
//!
//! Every leaf and internal node hash binds:
//! - node kind (leaf vs internal),
//! - tree kind (`OuterMain`, `OuterJoint`, `InnerDynamic`, `InnerStatic`),
//! - layout metadata (stage, joint block count/index, element byte width, column width),
//! - layer height (`0` for leaves, `1..=log_leaves` for internal nodes), and
//! - node address/index at that layer.

use core::{marker::PhantomData, mem::MaybeUninit};

use p3_maybe_rayon::prelude::*;

pub use crate::hash::Digest;
use crate::{
    algebra::fields::BinaryField,
    buffer::{AlignedBuf, slice_assume_init_ref},
    hash::{Blake3Hash, HashSpec, TreeDomain},
};

/// Default L1-resident subtree height (`1024` leaves = `32 KiB` of leaf digests, `64 KiB` full subtree).
pub(crate) const DEFAULT_SUBTREE_LOG: usize = 10;

#[inline]
pub(crate) fn write_fields<F: BinaryField>(fields: &[F], out: &mut Vec<u8>) {
    out.extend_from_slice(F::as_bytes(fields));
}

/// Complete binary Merkle tree stored as flat L1-built subtrees plus the small top levels.
pub struct MerkleTree<H: HashSpec = Blake3Hash> {
    subtree_log: usize,
    subtrees: AlignedBuf<Digest>,
    top_levels: Vec<Vec<Digest>>,
    log_leaves: usize,
    _hash: PhantomData<H>,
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

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        write_fields(&self.values, out);
        out.extend_from_slice(self.siblings.as_flattened());
        out.extend_from_slice(self.cap.as_flattened());
    }
}

/// Main commitment columns in sorted deduplicated query order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MainOpening<F> {
    pub values: Vec<F>,
    pub siblings: Vec<Digest>,
    pub cap: Vec<Digest>,
}

impl<F: BinaryField> MainOpening<F> {
    pub fn values_bytes(&self) -> usize {
        self.values.len() * F::NUM_BYTES
    }

    pub fn authentication_bytes(&self) -> usize {
        (self.siblings.len() + self.cap.len()) * size_of::<Digest>()
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        write_fields(&self.values, out);
        out.extend_from_slice(self.siblings.as_flattened());
        out.extend_from_slice(self.cap.as_flattened());
    }
}

/// Build internal levels `1..=subtree_log` of a single flat subtree block in L1 cache.
/// `level_keys[0]` is the leaf key; `level_keys[d]` (`1 <= d <= subtree_log`) is the layer-`d` internal key.
#[inline]
pub(crate) unsafe fn build_subtree_internal<H: HashSpec>(
    level_keys: &[Digest],
    block: &mut [MaybeUninit<Digest>],
    subtree_size: usize,
    base_leaf_index: u64,
) {
    debug_assert_eq!(block.len(), 2 * subtree_size);
    let mut src_off = 0usize;
    let mut len = subtree_size;
    let mut layer = 1usize;
    while len > 1 {
        let next_len = len >> 1;
        let dst_off = src_off + len;
        let (left, right) = block.split_at_mut(dst_off);
        let children = unsafe { slice_assume_init_ref(&left[src_off..src_off + len]) };
        let base_node_index = base_leaf_index >> layer;
        H::hash_node_level_indexed_uninit(
            &level_keys[layer],
            children,
            base_node_index,
            &mut right[..next_len],
        );
        src_off = dst_off;
        len = next_len;
        layer += 1;
    }
    block[2 * subtree_size - 1].write([0u8; 32]);
}

/// Hash `subtree_size` contiguous leaves of width `width` into `block[0..subtree_size]` and
/// immediately build all `subtree_log` internal levels in L1 cache.
#[inline]
pub(crate) fn hash_and_build_subtree<F: BinaryField, H: HashSpec>(
    level_keys: &[Digest],
    leaves_data: &[F],
    width: usize,
    base_leaf_index: u64,
    block: &mut [MaybeUninit<Digest>],
) {
    let subtree_size = block.len() / 2;
    let leaf_bytes = width * F::NUM_BYTES;
    H::hash_leaves_contiguous_indexed_uninit(
        &level_keys[0],
        F::as_bytes(leaves_data),
        leaf_bytes,
        base_leaf_index,
        &mut block[..subtree_size],
    );
    unsafe {
        build_subtree_internal::<H>(level_keys, block, subtree_size, base_leaf_index);
    }
}

impl<H: HashSpec> MerkleTree<H> {
    pub(crate) fn derive_level_keys(domain: TreeDomain, max_layer: usize) -> Vec<Digest> {
        let mut keys = Vec::with_capacity(max_layer + 1);
        keys.push(H::domain_key(&domain, false, 0));
        for layer in 1..=max_layer {
            keys.push(H::domain_key(&domain, true, layer as u8));
        }
        keys
    }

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
    /// Every element of `subtrees` must have been initialized.
    pub(crate) unsafe fn finish_from_subtrees(
        subtrees: AlignedBuf<MaybeUninit<Digest>>,
        num_leaves: usize,
        subtree_log: usize,
        domain: TreeDomain,
    ) -> Self {
        let subtrees = unsafe { subtrees.assume_init() };
        let log_leaves = num_leaves.ilog2() as usize;
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let num_subtrees = num_leaves >> subtree_log;
        let root_slot = block_len - 2;

        let mut roots = Vec::with_capacity(num_subtrees);
        for block in subtrees.chunks_exact(block_len) {
            roots.push(block[root_slot]);
        }
        let mut top_levels = vec![roots];
        let mut layer = subtree_log + 1;
        while top_levels.last().unwrap().len() > 1 {
            let prev = top_levels.last().unwrap();
            let mut next = vec![[0u8; 32]; prev.len() / 2];
            let nkey = H::domain_key(&domain, true, layer as u8);
            if next.len() >= 1024 {
                next.par_chunks_mut(256)
                    .zip(prev.par_chunks(512))
                    .enumerate()
                    .for_each(|(cid, (dst, src))| {
                        H::hash_node_level_indexed(&nkey, src, (cid * 256) as u64, dst);
                    });
            } else {
                H::hash_node_level_indexed(&nkey, prev, 0, &mut next);
            }
            top_levels.push(next);
            layer += 1;
        }
        Self {
            subtree_log,
            subtrees,
            top_levels,
            log_leaves,
            _hash: PhantomData,
        }
    }

    pub fn new<F: BinaryField>(values: &[F], width: usize, domain: TreeDomain) -> Self {
        assert_eq!(values.len() % width, 0);
        let num_leaves = values.len() / width;
        assert!(num_leaves.is_power_of_two());
        let (mut subtrees, subtree_log) = Self::allocate_arena(num_leaves, DEFAULT_SUBTREE_LOG);
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let level_keys = Self::derive_level_keys(domain, subtree_log);

        if (num_leaves >> subtree_log) >= 4 {
            subtrees
                .par_chunks_exact_mut(block_len)
                .zip(values.par_chunks_exact(subtree_size * width))
                .enumerate()
                .for_each(|(sid, (block, chunk))| {
                    hash_and_build_subtree::<F, H>(
                        &level_keys,
                        chunk,
                        width,
                        (sid * subtree_size) as u64,
                        block,
                    );
                });
        } else {
            subtrees
                .chunks_exact_mut(block_len)
                .zip(values.chunks_exact(subtree_size * width))
                .enumerate()
                .for_each(|(sid, (block, chunk))| {
                    hash_and_build_subtree::<F, H>(
                        &level_keys,
                        chunk,
                        width,
                        (sid * subtree_size) as u64,
                        block,
                    );
                });
        }

        unsafe { Self::finish_from_subtrees(subtrees, num_leaves, subtree_log, domain) }
    }

    pub fn new_split<F: BinaryField>(
        systematic: &[F],
        parity: &[F],
        width: usize,
        domain: TreeDomain,
    ) -> Self {
        assert_eq!(systematic.len() % width, 0);
        assert_eq!(parity.len() % width, 0);
        let sys_leaves = systematic.len() / width;
        let par_leaves = parity.len() / width;
        let num_leaves = sys_leaves + par_leaves;
        assert!(num_leaves.is_power_of_two());
        let subtree_log = DEFAULT_SUBTREE_LOG.min(sys_leaves.ilog2() as usize);
        let (mut subtrees, subtree_log) = Self::allocate_arena(num_leaves, subtree_log);
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let level_keys = Self::derive_level_keys(domain, subtree_log);

        let (sys_arena, par_arena) = subtrees.split_at_mut(2 * sys_leaves);
        sys_arena
            .par_chunks_exact_mut(block_len)
            .zip(systematic.par_chunks_exact(subtree_size * width))
            .enumerate()
            .for_each(|(sid, (block, chunk))| {
                hash_and_build_subtree::<F, H>(
                    &level_keys,
                    chunk,
                    width,
                    (sid * subtree_size) as u64,
                    block,
                );
            });
        par_arena
            .par_chunks_exact_mut(block_len)
            .zip(parity.par_chunks_exact(subtree_size * width))
            .enumerate()
            .for_each(|(sid, (block, chunk))| {
                hash_and_build_subtree::<F, H>(
                    &level_keys,
                    chunk,
                    width,
                    (sys_leaves + sid * subtree_size) as u64,
                    block,
                );
            });

        unsafe { Self::finish_from_subtrees(subtrees, num_leaves, subtree_log, domain) }
    }

    #[inline]
    pub fn root(&self) -> Digest {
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

    /// Open leaves at unique, strictly increasing `indices`.
    pub fn open<F: BinaryField>(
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

    /// Open main commitment columns from split `(systematic, parity)` storage at sorted unique `indices`.
    pub fn open_split<F: BinaryField>(
        &self,
        systematic: &[F],
        parity: &[F],
        width: usize,
        indices: &[usize],
        cap_log: usize,
    ) -> MainOpening<F> {
        let systematic_cols = systematic.len() / width;
        let (siblings, cap) = self.open_path(indices, cap_log);
        let mut out_values = Vec::with_capacity(indices.len() * width);
        for &j in indices {
            if j < systematic_cols {
                let start = j * width;
                out_values.extend_from_slice(&systematic[start..start + width]);
            } else {
                let start = (j - systematic_cols) * width;
                out_values.extend_from_slice(&parity[start..start + width]);
            }
        }
        MainOpening {
            values: out_values,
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

/// Verify a pruned Merkle multiproof on sorted unique `indices` under `H` and `domain`.
pub fn verify<F: BinaryField, H: HashSpec>(
    root: &Digest,
    indices: &[usize],
    opening: &MultiOpening<F>,
    width: usize,
    log_leaves: usize,
    cap_log: usize,
    domain: TreeDomain,
) -> bool {
    verify_raw::<F, H>(
        root,
        indices,
        &opening.values,
        &opening.siblings,
        &opening.cap,
        width,
        log_leaves,
        cap_log,
        domain,
    )
}

/// Verify a `MainOpening` on sorted unique `indices` under `H` and `domain`.
pub fn verify_main<F: BinaryField, H: HashSpec>(
    root: &Digest,
    indices: &[usize],
    opening: &MainOpening<F>,
    width: usize,
    log_leaves: usize,
    cap_log: usize,
    domain: TreeDomain,
) -> bool {
    verify_raw::<F, H>(
        root,
        indices,
        &opening.values,
        &opening.siblings,
        &opening.cap,
        width,
        log_leaves,
        cap_log,
        domain,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_raw<F: BinaryField, H: HashSpec>(
    root: &Digest,
    indices: &[usize],
    values: &[F],
    siblings: &[Digest],
    cap: &[Digest],
    width: usize,
    log_leaves: usize,
    cap_log: usize,
    domain: TreeDomain,
) -> bool {
    if cap_log > log_leaves
        || !valid_indices(indices, log_leaves)
        || values.len() != indices.len() * width
    {
        return false;
    }
    let lkey = H::domain_key(&domain, false, 0);
    let idx_u64: Vec<u64> = indices.iter().map(|&i| i as u64).collect();
    let mut digests = vec![[0u8; 32]; indices.len()];
    H::hash_leaves_indexed(
        &lkey,
        F::as_bytes(values),
        width * F::NUM_BYTES,
        &idx_u64,
        &mut digests,
    );
    let active = indices.iter().copied().zip(digests).collect();
    verify_path::<H>(root, active, siblings, cap, log_leaves, cap_log, domain)
}

fn valid_indices(indices: &[usize], log_leaves: usize) -> bool {
    indices.last().is_some_and(|&last| last < 1 << log_leaves)
        && indices.windows(2).all(|pair| pair[0] < pair[1])
}

fn verify_path<H: HashSpec>(
    root: &Digest,
    mut active: Vec<(usize, Digest)>,
    siblings: &[Digest],
    cap: &[Digest],
    log_leaves: usize,
    cap_log: usize,
    domain: TreeDomain,
) -> bool {
    if cap.len() != if cap_log == 0 { 0 } else { 1 << cap_log } {
        return false;
    }
    let mut siblings = siblings.iter();
    let mut pairs: Vec<[Digest; 2]> = Vec::with_capacity(active.len());
    let mut parent_indices: Vec<usize> = Vec::with_capacity(active.len());
    let mut parent_indices_u64: Vec<u64> = Vec::with_capacity(active.len());
    let mut parent_digests: Vec<Digest> = Vec::with_capacity(active.len());

    let stop_level = log_leaves - cap_log;
    for level in 0..stop_level {
        pairs.clear();
        parent_indices.clear();
        parent_indices_u64.clear();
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
                pairs.push([digest, sibling]);
            } else {
                pairs.push([sibling, digest]);
            }
            let parent = index >> 1;
            parent_indices.push(parent);
            parent_indices_u64.push(parent as u64);
        }
        parent_digests.resize(parent_indices.len(), [0u8; 32]);
        let nkey = H::domain_key(&domain, true, (level + 1) as u8);
        H::hash_node_pairs_indexed(&nkey, &pairs, &parent_indices_u64, &mut parent_digests);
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
    let mut level_nodes = cap.to_vec();
    let mut layer = stop_level + 1;
    while level_nodes.len() > 1 {
        let mut next = vec![[0u8; 32]; level_nodes.len() / 2];
        let nkey = H::domain_key(&domain, true, layer as u8);
        H::hash_node_level_indexed(&nkey, &level_nodes, 0, &mut next);
        level_nodes = next;
        layer += 1;
    }
    level_nodes[0] == *root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        algebra::fields::Poly128,
        hash::{Blake3Hash, Sha256Hash},
    };

    fn test_merkle_with_hash<H: HashSpec>() {
        let domain = TreeDomain::outer_main(Poly128::NUM_BYTES, 4);
        let values: Vec<_> = (0..32u128).map(Poly128::from_repr).collect();
        let tree = MerkleTree::<H>::new(&values, 4, domain);
        for mask in 1_usize..256 {
            let indices: Vec<_> = (0..8).filter(|i| mask & (1 << i) != 0).collect();
            for cap in 0..=3 {
                let mut proof = tree.open(&values, 4, &indices, cap);
                assert!(verify::<Poly128, H>(
                    &tree.root(),
                    &indices,
                    &proof,
                    4,
                    3,
                    cap,
                    domain
                ));
                // Domain mismatch must reject!
                let wrong_domain = TreeDomain::inner_dynamic(0, Poly128::NUM_BYTES, 4);
                assert!(!verify::<Poly128, H>(
                    &tree.root(),
                    &indices,
                    &proof,
                    4,
                    3,
                    cap,
                    wrong_domain
                ));
                // Flipping a value or sibling rejects.
                proof.values[0] += Poly128::ONE;
                assert!(!verify::<Poly128, H>(
                    &tree.root(),
                    &indices,
                    &proof,
                    4,
                    3,
                    cap,
                    domain
                ));
                proof.values[0] += Poly128::ONE;
                if !proof.siblings.is_empty() {
                    proof.siblings[0][0] ^= 1;
                    assert!(!verify::<Poly128, H>(
                        &tree.root(),
                        &indices,
                        &proof,
                        4,
                        3,
                        cap,
                        domain
                    ));
                    proof.siblings[0][0] ^= 1;
                }
            }
        }
    }

    #[test]
    fn domain_separated_merkle_passes_for_blake3_and_sha256() {
        test_merkle_with_hash::<Blake3Hash>();
        test_merkle_with_hash::<Sha256Hash>();
    }
}
