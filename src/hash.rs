//! Configurable 256-bit collision-resistant hash primitives (`BLAKE3` default, `SHA-256` optional)
//! with full domain separation for Merkle trees and chained Fiat-Shamir transcripts (§5.3 & §7.1).

use core::fmt;
use core::mem::MaybeUninit;

use sha2::{Digest as Sha2Digest, Sha256};

use crate::alloc_util::slice_as_uninit_mut;
use crate::blake3_simd;

pub type Digest = [u8; 32];

/// Runtime selector for the hash primitive (e.g. CLI `--hash blake3|sha256`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HashId {
    #[default]
    Blake3,
    Sha256,
}

impl HashId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blake3 => "blake3",
            Self::Sha256 => "sha256",
        }
    }
}

/// Distinct Merkle tree roles bound into leaf and internal node hashes (§5.3).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TreeKind {
    OuterMain = 1,
    OuterJoint = 2,
    InnerDynamic = 3,
    InnerStatic = 4,
}

/// Complete domain-separation descriptor for a Merkle tree (§5.3):
/// binds tree kind, stage index, joint-commitment block count/index, element width, and leaf width.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TreeDomain {
    pub kind: TreeKind,
    pub stage: u8,
    pub block_count: u32,
    pub block_index: u32,
    pub elem_bytes: u16,
    pub width: u32,
}

impl TreeDomain {
    pub const fn outer_main(elem_bytes: usize, rows: usize) -> Self {
        Self {
            kind: TreeKind::OuterMain,
            stage: 0,
            block_count: 1,
            block_index: 0,
            elem_bytes: elem_bytes as u16,
            width: rows as u32,
        }
    }

    pub const fn outer_joint(elem_bytes: usize, rows_per_block: usize, block_count: usize) -> Self {
        Self {
            kind: TreeKind::OuterJoint,
            stage: 0,
            block_count: block_count as u32,
            block_index: 0,
            elem_bytes: elem_bytes as u16,
            width: (rows_per_block * block_count) as u32,
        }
    }

    pub const fn inner_dynamic(stage: usize, elem_bytes: usize, width: usize) -> Self {
        Self {
            kind: TreeKind::InnerDynamic,
            stage: stage as u8,
            block_count: 1,
            block_index: 0,
            elem_bytes: elem_bytes as u16,
            width: width as u32,
        }
    }

    pub const fn inner_static(elem_bytes: usize, width: usize) -> Self {
        Self {
            kind: TreeKind::InnerStatic,
            stage: 0,
            block_count: 1,
            block_index: 0,
            elem_bytes: elem_bytes as u16,
            width: width as u32,
        }
    }

    /// Encode `(domain, is_internal, layer)` unambiguously into a fixed 32-byte tag block.
    #[inline]
    pub const fn encode_header(&self, is_internal: bool, layer: u8) -> [u8; 32] {
        let mut buf = [0u8; 32];
        // "CASTOR4\0" magic (8 bytes)
        buf[0] = b'C';
        buf[1] = b'A';
        buf[2] = b'S';
        buf[3] = b'T';
        buf[4] = b'O';
        buf[5] = b'R';
        buf[6] = b'4';
        buf[7] = 0;
        buf[8] = self.kind as u8;
        buf[9] = self.stage;
        buf[10] = is_internal as u8;
        buf[11] = layer;
        let bc = self.block_count.to_le_bytes();
        let bi = self.block_index.to_le_bytes();
        let eb = self.elem_bytes.to_le_bytes();
        let wd = self.width.to_le_bytes();
        buf[12] = bc[0];
        buf[13] = bc[1];
        buf[14] = bc[2];
        buf[15] = bc[3];
        buf[16] = bi[0];
        buf[17] = bi[1];
        buf[18] = bi[2];
        buf[19] = bi[3];
        buf[20] = eb[0];
        buf[21] = eb[1];
        buf[22] = wd[0];
        buf[23] = wd[1];
        buf[24] = wd[2];
        buf[25] = wd[3];
        buf
    }
}

/// Streaming byte hasher used for domain-separated digests and Fiat-Shamir transcripts.
pub trait StreamingHasher: Clone + Send + Sync {
    fn new() -> Self;
    fn update(&mut self, bytes: &[u8]);
    fn finalize_digest(self) -> Digest;
}

/// Extendable-output reader for squeezing uniform Fiat-Shamir challenges.
pub trait XofStream {
    fn fill(&mut self, out: &mut [u8]);
}

/// Pluggable 256-bit hash specification for Merkle trees and chained Fiat-Shamir transcripts.
pub trait HashSpec: Copy + Clone + Default + fmt::Debug + Send + Sync + 'static {
    const ID: HashId;
    const NAME: &'static str;

    type Hasher: StreamingHasher;
    type Xof: XofStream;

    /// Hash a single contiguous byte slice.
    fn hash_bytes(bytes: &[u8]) -> Digest {
        let mut h = Self::Hasher::new();
        h.update(bytes);
        h.finalize_digest()
    }

    /// Derive the 32-byte per-(tree-domain, node-kind, layer) key.
    fn domain_key(domain: &TreeDomain, is_internal: bool, layer: u8) -> Digest {
        Self::hash_bytes(&domain.encode_header(is_internal, layer))
    }

    /// Derive `(next_chain_digest, xof_stream)` from a finalized round digest `seed`,
    /// ensuring the chained digest and squeezed challenge bytes are domain-separated and independent.
    fn split_chain_and_xof(seed: &Digest) -> (Digest, Self::Xof);

    /// Hash a single indexed internal node `(left || right || index_u64_le)`.
    fn hash_node_indexed(key: &Digest, left: &Digest, right: &Digest, index: u64) -> Digest;

    /// Hash a contiguous level of `2 * out.len()` child digests with sequential parent indices.
    fn hash_node_level_indexed_uninit(
        key: &Digest,
        children: &[Digest],
        base_index: u64,
        out: &mut [MaybeUninit<Digest>],
    );

    /// Hash a contiguous level of child digests into initialized `out`.
    #[inline]
    fn hash_node_level_indexed(
        key: &Digest,
        children: &[Digest],
        base_index: u64,
        out: &mut [Digest],
    ) {
        let out_uninit = unsafe { slice_as_uninit_mut(out) };
        Self::hash_node_level_indexed_uninit(key, children, base_index, out_uninit);
    }

    /// Hash arbitrary indexed internal node pairs `(pairs[i], indices[i])` (verifier path).
    fn hash_node_pairs_indexed(
        key: &Digest,
        pairs: &[[Digest; 2]],
        indices: &[u64],
        out: &mut [Digest],
    );

    /// Hash a single indexed leaf `(payload || index_u64_le)`.
    fn hash_leaf_indexed(key: &Digest, payload: &[u8], index: u64) -> Digest;

    /// Hash contiguous fixed-size leaves with sequential indices `base_index .. base_index + out.len()`.
    fn hash_leaves_contiguous_indexed_uninit(
        key: &Digest,
        bytes: &[u8],
        leaf_bytes: usize,
        base_index: u64,
        out: &mut [MaybeUninit<Digest>],
    );

    /// Hash fixed-size leaves paired with arbitrary explicit indices (verifier path).
    fn hash_leaves_indexed(
        key: &Digest,
        bytes: &[u8],
        leaf_bytes: usize,
        indices: &[u64],
        out: &mut [Digest],
    );
}

// ============================================================================
// BLAKE3 Implementation (default, 16-way AVX-512 SIMD accelerated)
// ============================================================================

/// Default 256-bit BLAKE3 hash specification with 16-way AVX-512 Merkle kernels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Blake3Hash;

#[derive(Clone)]
pub struct Blake3Hasher(blake3::Hasher);

impl StreamingHasher for Blake3Hasher {
    #[inline]
    fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    #[inline]
    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    #[inline]
    fn finalize_digest(self) -> Digest {
        *self.0.finalize().as_bytes()
    }
}

pub struct Blake3Xof(blake3::OutputReader);

impl XofStream for Blake3Xof {
    #[inline]
    fn fill(&mut self, out: &mut [u8]) {
        self.0.fill(out);
    }
}

impl HashSpec for Blake3Hash {
    const ID: HashId = HashId::Blake3;
    const NAME: &'static str = "blake3";

    type Hasher = Blake3Hasher;
    type Xof = Blake3Xof;

    #[inline]
    fn split_chain_and_xof(seed: &Digest) -> (Digest, Self::Xof) {
        let mut h = blake3::Hasher::new_keyed(seed);
        h.update(b"castor/fs/split/v4");
        let mut reader = h.finalize_xof();
        let mut next_chain = [0u8; 32];
        reader.fill(&mut next_chain);
        (next_chain, Blake3Xof(reader))
    }

    #[inline]
    fn hash_node_indexed(key: &Digest, left: &Digest, right: &Digest, index: u64) -> Digest {
        blake3_simd::hash_node_indexed_single(key, left, right, index)
    }

    #[inline]
    fn hash_node_level_indexed_uninit(
        key: &Digest,
        children: &[Digest],
        base_index: u64,
        out: &mut [MaybeUninit<Digest>],
    ) {
        blake3_simd::hash_node_level_indexed_uninit(key, children, base_index, out);
    }

    #[inline]
    fn hash_node_pairs_indexed(
        key: &Digest,
        pairs: &[[Digest; 2]],
        indices: &[u64],
        out: &mut [Digest],
    ) {
        blake3_simd::hash_node_pairs_indexed(key, pairs, indices, out);
    }

    #[inline]
    fn hash_leaf_indexed(key: &Digest, payload: &[u8], index: u64) -> Digest {
        blake3_simd::hash_leaf_indexed_single(key, payload, index)
    }

    #[inline]
    fn hash_leaves_contiguous_indexed_uninit(
        key: &Digest,
        bytes: &[u8],
        leaf_bytes: usize,
        base_index: u64,
        out: &mut [MaybeUninit<Digest>],
    ) {
        blake3_simd::hash_leaves_contiguous_indexed_uninit(key, bytes, leaf_bytes, base_index, out);
    }

    #[inline]
    fn hash_leaves_indexed(
        key: &Digest,
        bytes: &[u8],
        leaf_bytes: usize,
        indices: &[u64],
        out: &mut [Digest],
    ) {
        blake3_simd::hash_leaves_indexed(key, bytes, leaf_bytes, indices, out);
    }
}

// ============================================================================
// SHA-256 Implementation (optional, SHA-NI hardware accelerated via `sha2/asm`)
// ============================================================================

/// Optional 256-bit SHA-256 hash specification (hardware SHA-NI via `sha2` `asm` feature).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sha256Hash;

#[derive(Clone)]
pub struct Sha256Hasher(Sha256);

impl StreamingHasher for Sha256Hasher {
    #[inline]
    fn new() -> Self {
        Self(Sha256::new())
    }

    #[inline]
    fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    #[inline]
    fn finalize_digest(self) -> Digest {
        self.0.finalize().into()
    }
}

/// Counter-mode SHA-256 XOF stream (`SHA256(key || counter_u64_le)`).
pub struct Sha256Xof {
    key: Digest,
    counter: u64,
    buf: [u8; 32],
    pos: usize,
}

impl XofStream for Sha256Xof {
    #[inline]
    fn fill(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.pos == 32 {
                let mut h = Sha256::new();
                h.update(self.key);
                h.update(self.counter.to_le_bytes());
                self.buf = h.finalize().into();
                self.counter += 1;
                self.pos = 0;
            }
            let take = out.len().min(32 - self.pos);
            out[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            out = &mut out[take..];
        }
    }
}

impl HashSpec for Sha256Hash {
    const ID: HashId = HashId::Sha256;
    const NAME: &'static str = "sha256";

    type Hasher = Sha256Hasher;
    type Xof = Sha256Xof;

    #[inline]
    fn split_chain_and_xof(seed: &Digest) -> (Digest, Self::Xof) {
        let mut h_chain = Sha256::new();
        h_chain.update(b"castor/fs/chain/v4");
        h_chain.update(seed);
        let next_chain: Digest = h_chain.finalize().into();

        let mut h_xof = Sha256::new();
        h_xof.update(b"castor/fs/xof/v4");
        h_xof.update(seed);
        let xof_key: Digest = h_xof.finalize().into();

        (
            next_chain,
            Sha256Xof {
                key: xof_key,
                counter: 0,
                buf: [0u8; 32],
                pos: 32,
            },
        )
    }

    #[inline]
    fn hash_node_indexed(key: &Digest, left: &Digest, right: &Digest, index: u64) -> Digest {
        // 32 + 32 + 32 + 8 = 104 bytes <= 119 bytes: fits in 2 SHA-256 compression blocks.
        let mut block = [0u8; 104];
        block[..32].copy_from_slice(key);
        block[32..64].copy_from_slice(left);
        block[64..96].copy_from_slice(right);
        block[96..104].copy_from_slice(&index.to_le_bytes());
        Sha256::digest(block).into()
    }

    #[inline]
    fn hash_node_level_indexed_uninit(
        key: &Digest,
        children: &[Digest],
        base_index: u64,
        out: &mut [MaybeUninit<Digest>],
    ) {
        debug_assert_eq!(children.len(), 2 * out.len());
        let (pairs, _) = children.as_chunks::<2>();
        for (i, (pair, dst)) in pairs.iter().zip(out).enumerate() {
            dst.write(Self::hash_node_indexed(
                key,
                &pair[0],
                &pair[1],
                base_index + i as u64,
            ));
        }
    }

    #[inline]
    fn hash_node_pairs_indexed(
        key: &Digest,
        pairs: &[[Digest; 2]],
        indices: &[u64],
        out: &mut [Digest],
    ) {
        for ((pair, &idx), dst) in pairs.iter().zip(indices).zip(out) {
            *dst = Self::hash_node_indexed(key, &pair[0], &pair[1], idx);
        }
    }

    #[inline]
    fn hash_leaf_indexed(key: &Digest, payload: &[u8], index: u64) -> Digest {
        let mut h = Sha256::new();
        h.update(key);
        h.update(payload);
        h.update(index.to_le_bytes());
        h.finalize().into()
    }

    #[inline]
    fn hash_leaves_contiguous_indexed_uninit(
        key: &Digest,
        bytes: &[u8],
        leaf_bytes: usize,
        base_index: u64,
        out: &mut [MaybeUninit<Digest>],
    ) {
        debug_assert_eq!(bytes.len(), leaf_bytes * out.len());
        for (i, (chunk, dst)) in bytes.chunks_exact(leaf_bytes).zip(out).enumerate() {
            dst.write(Self::hash_leaf_indexed(key, chunk, base_index + i as u64));
        }
    }

    #[inline]
    fn hash_leaves_indexed(
        key: &Digest,
        bytes: &[u8],
        leaf_bytes: usize,
        indices: &[u64],
        out: &mut [Digest],
    ) {
        for ((chunk, &idx), dst) in bytes.chunks_exact(leaf_bytes).zip(indices).zip(out) {
            *dst = Self::hash_leaf_indexed(key, chunk, idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_hash_spec<H: HashSpec>() {
        let d0 = TreeDomain::outer_main(16, 32);
        let d1 = TreeDomain::inner_dynamic(0, 16, 8);
        let d2 = TreeDomain::inner_static(16, 24);
        let k_leaf = H::domain_key(&d0, false, 0);
        let k_node1 = H::domain_key(&d0, true, 1);
        let k_node2 = H::domain_key(&d0, true, 2);
        assert_ne!(k_leaf, k_node1);
        assert_ne!(k_node1, k_node2);
        assert_ne!(k_leaf, H::domain_key(&d1, false, 0));
        assert_ne!(k_leaf, H::domain_key(&d2, false, 0));

        // Indexed node level matches single-node hash across non-multiple-of-16 lengths.
        let children: Vec<Digest> = (0..74usize)
            .map(|i| core::array::from_fn(|j| ((i * 29 + j * 7 + 3) & 0xff) as u8))
            .collect();
        let mut level_out = vec![[0u8; 32]; 37];
        H::hash_node_level_indexed(&k_node1, &children, 100, &mut level_out);
        for (i, pair) in children.chunks_exact(2).enumerate() {
            assert_eq!(
                level_out[i],
                H::hash_node_indexed(&k_node1, &pair[0], &pair[1], 100 + i as u64)
            );
            assert_ne!(
                level_out[i],
                H::hash_node_indexed(&k_node1, &pair[0], &pair[1], 101 + i as u64)
            );
        }

        // Arbitrary indexed pairs path
        let pairs: Vec<[Digest; 2]> = children.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let indices: Vec<u64> = (0..37).map(|i| i as u64 * 17 + 5).collect();
        let mut pairs_out = vec![[0u8; 32]; 37];
        H::hash_node_pairs_indexed(&k_node1, &pairs, &indices, &mut pairs_out);
        for i in 0..37 {
            assert_eq!(
                pairs_out[i],
                H::hash_node_indexed(&k_node1, &pairs[i][0], &pairs[i][1], indices[i])
            );
        }

        // Indexed leaves across all block remainder classes (16, 32, 56, 60, 64, 128, 512, 1016, 1024, 2048)
        for leaf_bytes in [16usize, 32, 56, 60, 64, 128, 512, 1016, 1024, 2048] {
            let count = 35;
            let data: Vec<u8> = (0..count * leaf_bytes)
                .map(|i| ((i * 131 + 19) & 0xff) as u8)
                .collect();
            let mut got = vec![[0u8; 32]; count];
            let got_uninit = unsafe { slice_as_uninit_mut(&mut got) };
            H::hash_leaves_contiguous_indexed_uninit(&k_leaf, &data, leaf_bytes, 42, got_uninit);
            for (i, leaf) in data.chunks_exact(leaf_bytes).enumerate() {
                assert_eq!(
                    got[i],
                    H::hash_leaf_indexed(&k_leaf, leaf, 42 + i as u64),
                    "hash={} leaf_bytes={leaf_bytes} i={i}",
                    H::NAME
                );
            }

            let idxs: Vec<u64> = (0..count).map(|i| (i as u64) * 97 + 3).collect();
            let mut got2 = vec![[0u8; 32]; count];
            H::hash_leaves_indexed(&k_leaf, &data, leaf_bytes, &idxs, &mut got2);
            for (i, leaf) in data.chunks_exact(leaf_bytes).enumerate() {
                assert_eq!(got2[i], H::hash_leaf_indexed(&k_leaf, leaf, idxs[i]));
            }
        }

        // XOF split determinism and separation
        let seed = H::hash_bytes(b"seed-test");
        let (c1, mut x1) = H::split_chain_and_xof(&seed);
        let (c2, mut x2) = H::split_chain_and_xof(&seed);
        assert_eq!(c1, c2);
        assert_ne!(c1, seed);
        let mut b1 = [0u8; 100];
        let mut b2 = [0u8; 100];
        x1.fill(&mut b1);
        x2.fill(&mut b2);
        assert_eq!(b1, b2);
        assert_ne!(&b1[..32], &c1);
    }

    #[test]
    fn blake3_and_sha256_hash_specs_pass() {
        test_hash_spec::<Blake3Hash>();
        test_hash_spec::<Sha256Hash>();
    }

    #[test]
    fn tree_domain_outer_joint_fields_and_separation() {
        let dom = TreeDomain::outer_joint(16, 32, 3);
        assert_eq!(dom.kind, TreeKind::OuterJoint);
        assert_eq!(dom.elem_bytes, 16);
        assert_eq!(dom.block_count, 3);
        assert_eq!(dom.width, 96);
        assert_ne!(
            dom.encode_header(false, 0),
            TreeDomain::outer_main(16, 96).encode_header(false, 0)
        );
        assert_ne!(
            dom.encode_header(false, 0),
            TreeDomain::outer_joint(16, 16, 6).encode_header(false, 0)
        );
    }
}
