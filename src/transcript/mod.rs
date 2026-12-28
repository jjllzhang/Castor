//! Chained Fiat-Shamir transcript generic over `HashSpec` (`BLAKE3` default, `SHA-256` optional) (§5.3).
//!
//! Each round request binds:
//! - explicit round type tag,
//! - monotonically increasing round index,
//! - previous 256-bit chained transcript digest, and
//! - all prover messages absorbed since the previous challenge;
//!   and outputs an independent uniform 256-bit next chained digest plus a uniform challenge stream.
//!
//! Supports:
//! - Commit-phase OOD derivation `H_ood(id, rt) -> (zetas, ell_0)` and joint-commitment
//!   `H_ood^joint(id, B, rt, b) -> (zetas, ell_0)`.
//! - Ordered distinct without-replacement column sampling (Protocol 1 Step 4).
//! - Independent uniform with-replacement column sampling (Protocol 2 Steps 2 & 3).

use core::marker::PhantomData;
use std::collections::HashMap;

use crate::{
    ChallengeField,
    algebra::fields::BinaryField,
    hash::{Blake3Hash, Digest, HashSpec, StreamingHasher, XofStream},
};

/// Chained Fiat-Shamir transcript parameterized by a 256-bit `HashSpec`.
#[derive(Clone)]
pub struct Transcript<H: HashSpec = Blake3Hash> {
    chain: Digest,
    round_idx: u64,
    pending: H::Hasher,
    _hash: PhantomData<H>,
}

impl<H: HashSpec> Transcript<H> {
    pub fn new(label: &[u8]) -> Self {
        let mut h = H::Hasher::new();
        h.update(b"castor/transcript/v4/");
        h.update(H::NAME.as_bytes());
        h.update(&(label.len() as u64).to_le_bytes());
        h.update(label);
        let chain = h.finalize_digest();
        Self {
            chain,
            round_idx: 0,
            pending: Self::start_round_hasher(&chain, 0),
            _hash: PhantomData,
        }
    }

    fn start_round_hasher(chain: &Digest, round_idx: u64) -> H::Hasher {
        let mut h = H::Hasher::new();
        h.update(b"castor/fs/round/v4");
        h.update(chain);
        h.update(&round_idx.to_le_bytes());
        h
    }

    /// Return the current chained transcript digest (useful when binding frontends such as Ring-Switching).
    #[inline]
    pub fn chain_digest(&self) -> Digest {
        self.chain
    }

    #[inline]
    fn frame(&mut self, label: &[u8], len: usize) {
        self.pending.update(&(label.len() as u64).to_le_bytes());
        self.pending.update(label);
        self.pending.update(&(len as u64).to_le_bytes());
    }

    pub fn absorb(&mut self, label: &[u8], bytes: &[u8]) {
        self.frame(label, bytes.len());
        self.pending.update(bytes);
    }

    pub fn absorb_u64(&mut self, label: &[u8], val: u64) {
        self.absorb(label, &val.to_le_bytes());
    }

    pub fn absorb_fields<F: BinaryField>(&mut self, label: &[u8], values: &[F]) {
        self.frame(label, values.len() * F::NUM_BYTES);
        self.pending.update(F::as_bytes(values));
    }

    /// Close the current round with `round_tag`, advance the chained digest, and return an independent XOF stream.
    fn finish_round(&mut self, round_tag: &[u8], out_meta: &[u8]) -> H::Xof {
        self.frame(b"challenge-tag", round_tag.len() + out_meta.len());
        self.pending.update(round_tag);
        self.pending.update(out_meta);
        let next_idx = self.round_idx + 1;
        let finished = core::mem::replace(&mut self.pending, H::Hasher::new());
        let seed = finished.finalize_digest();
        let (next_chain, xof) = H::split_chain_and_xof(&seed);
        self.chain = next_chain;
        self.round_idx = next_idx;
        self.pending = Self::start_round_hasher(&self.chain, self.round_idx);
        xof
    }

    pub fn field(&mut self, label: &[u8]) -> ChallengeField {
        let mut xof = self.finish_round(label, &(16u64).to_le_bytes());
        let mut bytes = [0u8; 16];
        xof.fill(&mut bytes);
        ChallengeField::from_le_bytes(bytes)
    }

    pub fn fields(&mut self, label: &[u8], count: usize) -> Vec<ChallengeField> {
        let mut out = ChallengeField::zero_vec(count);
        let mut xof = self.finish_round(label, &((count * 16) as u64).to_le_bytes());
        xof.fill(ChallengeField::as_bytes_mut(&mut out));
        out
    }

    /// Sample `count` distinct column indices in `0..width` uniformly without replacement,
    /// preserving the exact sampled ordered `q`-tuple (Protocol 1 Step 4).
    pub fn columns_without_replacement(
        &mut self,
        label: &[u8],
        count: usize,
        width: usize,
    ) -> Vec<usize> {
        assert!(count <= width);
        let mut meta = [0u8; 17];
        meta[0] = 0; // without replacement tag
        meta[1..9].copy_from_slice(&(count as u64).to_le_bytes());
        meta[9..17].copy_from_slice(&(width as u64).to_le_bytes());
        let mut xof = self.finish_round(label, &meta);

        let mut buf = [0u8; 512];
        let mut pos = buf.len();
        let mut next_u64 = || -> u64 {
            if pos >= buf.len() {
                xof.fill(&mut buf);
                pos = 0;
            }
            let val = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            pos += 8;
            val
        };

        let mut positions = HashMap::with_capacity(count);
        (width + 1 - count..=width)
            .rev()
            .map(|remaining| {
                let bound = remaining as u64;
                let threshold = bound.wrapping_neg() % bound;
                let draw = loop {
                    let candidate = next_u64();
                    if candidate >= threshold {
                        break (candidate % bound) as usize;
                    }
                };
                let picked = positions.remove(&draw).unwrap_or(draw);
                let last = remaining - 1;
                if draw != last {
                    let replacement = positions.remove(&last).unwrap_or(last);
                    positions.insert(draw, replacement);
                }
                picked
            })
            .collect()
    }

    /// Sample `count` independent uniform column indices in `0..width` WITH replacement
    /// (Protocol 2 Steps 2 & 3), preserving the exact ordered tuple including multiplicities.
    pub fn columns_with_replacement(
        &mut self,
        label: &[u8],
        count: usize,
        width: usize,
    ) -> Vec<usize> {
        assert!(width > 0);
        let mut meta = [0u8; 17];
        meta[0] = 1; // with replacement tag
        meta[1..9].copy_from_slice(&(count as u64).to_le_bytes());
        meta[9..17].copy_from_slice(&(width as u64).to_le_bytes());
        let mut xof = self.finish_round(label, &meta);

        let mut buf = [0u8; 512];
        let mut pos = buf.len();
        let mut next_u64 = || -> u64 {
            if pos >= buf.len() {
                xof.fill(&mut buf);
                pos = 0;
            }
            let val = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            pos += 8;
            val
        };

        if width.is_power_of_two() {
            let mask = (width - 1) as u64;
            (0..count).map(|_| (next_u64() & mask) as usize).collect()
        } else {
            let bound = width as u64;
            let threshold = bound.wrapping_neg() % bound;
            (0..count)
                .map(|_| {
                    loop {
                        let candidate = next_u64();
                        if candidate >= threshold {
                            break (candidate % bound) as usize;
                        }
                    }
                })
                .collect()
        }
    }
}

/// Commit-phase OOD oracle `H_ood(id, rt) -> ((zeta_1, ..., zeta_t), ell_0)` (§5.3).
pub fn derive_ood_points<H: HashSpec>(
    param_id: &Digest,
    root: &Digest,
    num_points: usize,
    dims: usize,
) -> (Vec<Vec<ChallengeField>>, Digest) {
    let mut h = H::Hasher::new();
    h.update(b"castor/ood/single/v4");
    h.update(param_id);
    h.update(root);
    h.update(&(num_points as u64).to_le_bytes());
    h.update(&(dims as u64).to_le_bytes());
    let seed = h.finalize_digest();
    let (ell_0, mut xof) = H::split_chain_and_xof(&seed);
    let mut flat = ChallengeField::zero_vec(num_points * dims);
    xof.fill(ChallengeField::as_bytes_mut(&mut flat));
    let pts = if dims == 0 {
        vec![Vec::new(); num_points]
    } else {
        flat.chunks_exact(dims)
            .map(<[ChallengeField]>::to_vec)
            .collect()
    };
    (pts, ell_0)
}

/// Joint-commitment OOD oracle `H_ood^joint(id, B, rt, b) -> ((zeta_{b,1..t}), ell_{0,b})` (§5.4).
pub fn derive_joint_ood_points<H: HashSpec>(
    param_id: &Digest,
    num_tables: usize,
    root: &Digest,
    block_idx: usize,
    num_points: usize,
    dims: usize,
) -> (Vec<Vec<ChallengeField>>, Digest) {
    let mut h = H::Hasher::new();
    h.update(b"castor/ood/joint/v4");
    h.update(param_id);
    h.update(&(num_tables as u64).to_le_bytes());
    h.update(root);
    h.update(&(block_idx as u64).to_le_bytes());
    h.update(&(num_points as u64).to_le_bytes());
    h.update(&(dims as u64).to_le_bytes());
    let seed = h.finalize_digest();
    let (ell_0, mut xof) = H::split_chain_and_xof(&seed);
    let mut flat = ChallengeField::zero_vec(num_points * dims);
    xof.fill(ChallengeField::as_bytes_mut(&mut flat));
    let pts = if dims == 0 {
        vec![Vec::new(); num_points]
    } else {
        flat.chunks_exact(dims)
            .map(<[ChallengeField]>::to_vec)
            .collect()
    };
    (pts, ell_0)
}

/// Deduplicate and sort a raw query tuple `raw` into `(unique_sorted, map_raw_to_unique)`
/// so repeated positions are authenticated only once while preserving original order & multiplicity (§5.3).
pub(crate) fn dedup_queries(raw: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut unique: Vec<usize> = raw.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let map = raw
        .iter()
        .map(|q| unique.binary_search(q).expect("query present in unique"))
        .collect();
    (unique, map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::{Blake3Hash, Sha256Hash};

    fn test_transcript<H: HashSpec>() {
        let mut a = Transcript::<H>::new(b"castor-test");
        let mut b = a.clone();
        a.absorb(b"commitment", b"test");
        b.absorb(b"commitment", b"test");
        let wo = a.columns_without_replacement(b"wo", 8, 8);
        assert_eq!(wo, b.columns_without_replacement(b"wo", 8, 8));
        let mut sorted = wo;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());

        let wr = a.columns_with_replacement(b"wr", 20, 8);
        assert_eq!(wr, b.columns_with_replacement(b"wr", 20, 8));
        assert!(wr.iter().all(|&x| x < 8));
        let (uniq, map) = dedup_queries(&wr);
        for (i, &idx) in map.iter().enumerate() {
            assert_eq!(uniq[idx], wr[i]);
        }

        assert_eq!(a.field(b"c1"), b.field(b"c1"));
        assert_eq!(a.fields(b"c2", 16), b.fields(b"c2", 16));
        a.absorb(b"a", b"bc");
        b.absorb(b"ab", b"c");
        assert_ne!(a.field(b"c3"), b.field(b"c3"));

        let id = H::hash_bytes(b"param-id");
        let rt = H::hash_bytes(b"root");
        let (p1, l1) = derive_ood_points::<H>(&id, &rt, 2, 10);
        let (p2, l2) = derive_ood_points::<H>(&id, &rt, 2, 10);
        assert_eq!((p1, l1), (p2, l2));
        let (j0, jl0) = derive_joint_ood_points::<H>(&id, 3, &rt, 0, 2, 10);
        let (j1, jl1) = derive_joint_ood_points::<H>(&id, 3, &rt, 1, 2, 10);
        assert_ne!(j0, j1);
        assert_ne!(jl0, jl1);
    }

    #[test]
    fn transcripts_pass_for_blake3_and_sha256() {
        test_transcript::<Blake3Hash>();
        test_transcript::<Sha256Hash>();
    }
}
