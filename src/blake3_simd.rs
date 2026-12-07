//! 16-way AVX-512 Keyed BLAKE3 compression for Merkle leaves (<= 1024 B) and 64-byte nodes.
//!
//! Matches `blake3::Hasher::new_keyed(&key)` bit-for-bit on every input length.
//! For large leaves (> 1024 B, e.g. Brakedown columns), delegates directly to `blake3::Hasher::new_keyed`
//! on the contiguous raw byte slice, which activates `blake3`'s own internal 16-way AVX-512 chunk tree.

pub type Digest = [u8; 32];

/// Derive a 32-byte keyed-BLAKE3 domain separation key.
#[inline]
pub(crate) fn derive_domain_key(label: &[u8], elem_bytes: usize, width: usize) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(label);
    hasher.update(&(elem_bytes as u64).to_le_bytes());
    hasher.update(&(width as u64).to_le_bytes());
    *hasher.finalize().as_bytes()
}

/// Derive the fixed 32-byte key for 64-byte Merkle internal nodes (`left || right`).
#[inline]
pub(crate) fn node_key() -> [u8; 32] {
    *blake3::hash(b"castor/node/v2").as_bytes()
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
pub(crate) fn key_to_words(key: &[u8; 32]) -> [u32; 8] {
    core::array::from_fn(|i| u32::from_le_bytes(key[4 * i..4 * i + 4].try_into().unwrap()))
}

/// Hash a single message using keyed BLAKE3 (fast path for large slices or tails).
#[inline]
pub(crate) fn hash_single_keyed(key: &[u8; 32], bytes: &[u8]) -> Digest {
    let mut hasher = blake3::Hasher::new_keyed(key);
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

/// Hash a single 64-byte internal node `(left || right)` using keyed BLAKE3.
#[inline]
pub(crate) fn hash_node_single(key: &[u8; 32], left: &Digest, right: &Digest) -> Digest {
    let mut block = [0u8; 64];
    block[..32].copy_from_slice(left);
    block[32..].copy_from_slice(right);
    hash_single_keyed(key, &block)
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
pub(crate) mod avx512 {
    use core::arch::x86_64::*;

    use super::Digest;

    const IV: [u32; 8] = [
        0x6A09_E667,
        0xBB67_AE85,
        0x3C6E_F372,
        0xA54F_F53A,
        0x510E_527F,
        0x9B05_688C,
        0x1F83_D9AB,
        0x5BE0_CD19,
    ];

    const CHUNK_START: u32 = 1 << 0;
    const CHUNK_END: u32 = 1 << 1;
    const ROOT: u32 = 1 << 3;
    const KEYED_HASH: u32 = 1 << 4;

    const MSG_SCHEDULE: [[usize; 16]; 7] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
        [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
        [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
        [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
        [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
        [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
    ];

    #[inline(always)]
    unsafe fn g(
        v: &mut [__m512i; 16],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        mx: __m512i,
        my: __m512i,
    ) {
        unsafe {
            v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), mx);
            v[d] = _mm512_ror_epi32::<16>(_mm512_xor_si512(v[d], v[a]));
            v[c] = _mm512_add_epi32(v[c], v[d]);
            v[b] = _mm512_ror_epi32::<12>(_mm512_xor_si512(v[b], v[c]));
            v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), my);
            v[d] = _mm512_ror_epi32::<8>(_mm512_xor_si512(v[d], v[a]));
            v[c] = _mm512_add_epi32(v[c], v[d]);
            v[b] = _mm512_ror_epi32::<7>(_mm512_xor_si512(v[b], v[c]));
        }
    }

    #[inline(always)]
    unsafe fn round(v: &mut [__m512i; 16], m: &[__m512i; 16], r: usize) {
        let s = &MSG_SCHEDULE[r];
        unsafe {
            g(v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
    }

    #[inline(always)]
    unsafe fn compress16_block(
        cv: &mut [__m512i; 8],
        m: &[__m512i; 16],
        block_len: u32,
        flags: u32,
    ) {
        unsafe {
            let mut v = [
                cv[0],
                cv[1],
                cv[2],
                cv[3],
                cv[4],
                cv[5],
                cv[6],
                cv[7],
                _mm512_set1_epi32(IV[0] as i32),
                _mm512_set1_epi32(IV[1] as i32),
                _mm512_set1_epi32(IV[2] as i32),
                _mm512_set1_epi32(IV[3] as i32),
                _mm512_setzero_si512(), // counter low = 0
                _mm512_setzero_si512(), // counter high = 0
                _mm512_set1_epi32(block_len as i32),
                _mm512_set1_epi32(flags as i32),
            ];
            round(&mut v, m, 0);
            round(&mut v, m, 1);
            round(&mut v, m, 2);
            round(&mut v, m, 3);
            round(&mut v, m, 4);
            round(&mut v, m, 5);
            round(&mut v, m, 6);
            for i in 0..8 {
                cv[i] = _mm512_xor_si512(v[i], v[i + 8]);
            }
        }
    }

    /// In-register 16×16 `u32` transpose: `r[row][col]` -> `out[col][row]`.
    #[inline(always)]
    unsafe fn transpose_16x16_u32(r: [__m512i; 16]) -> [__m512i; 16] {
        unsafe {
            let mut t0 = [_mm512_setzero_si512(); 16];
            for k in 0..8 {
                t0[2 * k] = _mm512_unpacklo_epi32(r[2 * k], r[2 * k + 1]);
                t0[2 * k + 1] = _mm512_unpackhi_epi32(r[2 * k], r[2 * k + 1]);
            }
            let mut t1 = [_mm512_setzero_si512(); 16];
            for g in 0..4 {
                let b = 4 * g;
                t1[b] = _mm512_unpacklo_epi64(t0[b], t0[b + 2]);
                t1[b + 1] = _mm512_unpackhi_epi64(t0[b], t0[b + 2]);
                t1[b + 2] = _mm512_unpacklo_epi64(t0[b + 1], t0[b + 3]);
                t1[b + 3] = _mm512_unpackhi_epi64(t0[b + 1], t0[b + 3]);
            }
            let mut out = [_mm512_setzero_si512(); 16];
            for c in 0..4 {
                let a0 = _mm512_shuffle_i32x4::<0x44>(t1[c], t1[4 + c]);
                let a1 = _mm512_shuffle_i32x4::<0xee>(t1[c], t1[4 + c]);
                let b0 = _mm512_shuffle_i32x4::<0x44>(t1[8 + c], t1[12 + c]);
                let b1 = _mm512_shuffle_i32x4::<0xee>(t1[8 + c], t1[12 + c]);
                out[c] = _mm512_shuffle_i32x4::<0x88>(a0, b0);
                out[4 + c] = _mm512_shuffle_i32x4::<0xdd>(a0, b0);
                out[8 + c] = _mm512_shuffle_i32x4::<0x88>(a1, b1);
                out[12 + c] = _mm512_shuffle_i32x4::<0xdd>(a1, b1);
            }
            out
        }
    }

    /// Transpose 8 ZMMs (`h[word][lane]`) into 16 contiguous 32-byte digests at `out`.
    #[inline(always)]
    unsafe fn store_16_digests(h: [__m512i; 8], out: *mut Digest) {
        unsafe {
            let mut t0 = [_mm512_setzero_si512(); 8];
            for k in 0..4 {
                t0[2 * k] = _mm512_unpacklo_epi32(h[2 * k], h[2 * k + 1]);
                t0[2 * k + 1] = _mm512_unpackhi_epi32(h[2 * k], h[2 * k + 1]);
            }
            let t1 = [
                _mm512_unpacklo_epi64(t0[0], t0[2]),
                _mm512_unpackhi_epi64(t0[0], t0[2]),
                _mm512_unpacklo_epi64(t0[1], t0[3]),
                _mm512_unpackhi_epi64(t0[1], t0[3]),
                _mm512_unpacklo_epi64(t0[4], t0[6]),
                _mm512_unpackhi_epi64(t0[4], t0[6]),
                _mm512_unpacklo_epi64(t0[5], t0[7]),
                _mm512_unpackhi_epi64(t0[5], t0[7]),
            ];
            for j in 0..4 {
                let s0 = _mm512_shuffle_i32x4::<0x44>(t1[j], t1[4 + j]);
                let p0 = _mm512_shuffle_i32x4::<0xd8>(s0, s0);
                _mm256_storeu_si256(out.add(j).cast(), _mm512_castsi512_si256(p0));
                _mm256_storeu_si256(out.add(4 + j).cast(), _mm512_extracti64x4_epi64::<1>(p0));

                let s1 = _mm512_shuffle_i32x4::<0xee>(t1[j], t1[4 + j]);
                let p1 = _mm512_shuffle_i32x4::<0xd8>(s1, s1);
                _mm256_storeu_si256(out.add(8 + j).cast(), _mm512_castsi512_si256(p1));
                _mm256_storeu_si256(out.add(12 + j).cast(), _mm512_extracti64x4_epi64::<1>(p1));
            }
        }
    }

    /// Hash 16 contiguous 64-byte internal nodes (`pairs[i] = [left_i, right_i]`) in 1 compression!
    #[inline]
    pub(crate) unsafe fn hash16_nodes(
        key_words: &[u32; 8],
        pairs: *const [Digest; 2],
        out: *mut Digest,
    ) {
        unsafe {
            let mut cv = core::array::from_fn(|i| _mm512_set1_epi32(key_words[i] as i32));
            let rows = core::array::from_fn(|i| _mm512_loadu_si512(pairs.add(i).cast()));
            let m = transpose_16x16_u32(rows);
            compress16_block(&mut cv, &m, 64, KEYED_HASH | CHUNK_START | CHUNK_END | ROOT);
            store_16_digests(cv, out);
        }
    }

    /// Hash 16 independent single-chunk leaves (`1 <= leaf_bytes <= 1024`) from `ptrs[0..16]`.
    #[inline]
    pub(crate) unsafe fn hash16_leaves_ptrs(
        key_words: &[u32; 8],
        ptrs: [*const u8; 16],
        leaf_bytes: usize,
        out: *mut Digest,
    ) {
        debug_assert!(leaf_bytes > 0 && leaf_bytes <= 1024);
        let num_blocks = leaf_bytes.div_ceil(64);
        unsafe {
            let mut cv = core::array::from_fn(|i| _mm512_set1_epi32(key_words[i] as i32));
            for b in 0..num_blocks {
                let offset = b * 64;
                let rem = leaf_bytes - offset;
                let block_len = rem.min(64);
                let rows = if block_len == 64 {
                    core::array::from_fn(|i| _mm512_loadu_si512(ptrs[i].add(offset).cast()))
                } else {
                    let mask = (1u64 << block_len) - 1;
                    core::array::from_fn(|i| {
                        _mm512_maskz_loadu_epi8(mask, ptrs[i].add(offset).cast())
                    })
                };
                let m = transpose_16x16_u32(rows);
                let mut flags = KEYED_HASH;
                if b == 0 {
                    flags |= CHUNK_START;
                }
                if b + 1 == num_blocks {
                    flags |= CHUNK_END | ROOT;
                }
                compress16_block(&mut cv, &m, block_len as u32, flags);
            }
            store_16_digests(cv, out);
        }
    }

    /// Hash 16 contiguous single-chunk leaves (`1 <= leaf_bytes <= 1024`) starting at `base`.
    #[inline]
    pub(crate) unsafe fn hash16_leaves_contiguous(
        key_words: &[u32; 8],
        base: *const u8,
        leaf_bytes: usize,
        out: *mut Digest,
    ) {
        unsafe {
            let ptrs = core::array::from_fn(|i| base.add(i * leaf_bytes));
            hash16_leaves_ptrs(key_words, ptrs, leaf_bytes, out);
        }
    }
}

/// Hash a slice of `2 * out.len()` child digests into uninitialized `out` using 16-way AVX-512.
#[inline]
pub(crate) fn hash_node_level_uninit(
    key: &[u8; 32],
    children: &[Digest],
    out: &mut [core::mem::MaybeUninit<Digest>],
) {
    debug_assert_eq!(children.len(), 2 * out.len());
    let (pairs, _) = children.as_chunks::<2>();
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    let (pairs, out) = {
        let key_words = key_to_words(key);
        let (p_chunks, p_tail) = pairs.as_chunks::<16>();
        let (o_chunks, o_tail) = out.as_chunks_mut::<16>();
        for (p, o) in p_chunks.iter().zip(o_chunks) {
            unsafe {
                avx512::hash16_nodes(&key_words, p.as_ptr(), o.as_mut_ptr().cast::<Digest>());
            }
        }
        (p_tail, o_tail)
    };
    for (pair, dst) in pairs.iter().zip(out) {
        dst.write(hash_node_single(key, &pair[0], &pair[1]));
    }
}

/// Hash a slice of `2 * out.len()` child digests into `out.len()` parent digests using 16-way AVX-512.
#[inline]
pub(crate) fn hash_node_level(key: &[u8; 32], children: &[Digest], out: &mut [Digest]) {
    // SAFETY: `hash_node_level_uninit` only writes initialized `Digest` values.
    let out_uninit = unsafe { crate::alloc_util::slice_as_uninit_mut(out) };
    hash_node_level_uninit(key, children, out_uninit);
}

/// Hash a slice of contiguous fixed-size leaves into uninitialized `out` (16-way AVX-512 for
/// `<= 1024 B`, zero-copy `blake3::Hasher::new_keyed` for `> 1024 B`).
#[inline]
pub(crate) fn hash_leaves_contiguous_uninit(
    key: &[u8; 32],
    bytes: &[u8],
    leaf_bytes: usize,
    out: &mut [core::mem::MaybeUninit<Digest>],
) {
    debug_assert_eq!(bytes.len(), leaf_bytes * out.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if leaf_bytes > 0 && leaf_bytes <= 1024 {
        let key_words = key_to_words(key);
        let (o_chunks, o_tail) = out.as_chunks_mut::<16>();
        let full = o_chunks.len() * 16;
        for (i, o) in o_chunks.iter_mut().enumerate() {
            unsafe {
                avx512::hash16_leaves_contiguous(
                    &key_words,
                    bytes.as_ptr().add(i * 16 * leaf_bytes),
                    leaf_bytes,
                    o.as_mut_ptr().cast::<Digest>(),
                );
            }
        }
        for (i, dst) in o_tail.iter_mut().enumerate() {
            let start = (full + i) * leaf_bytes;
            dst.write(hash_single_keyed(key, &bytes[start..start + leaf_bytes]));
        }
        return;
    }
    for (chunk, dst) in bytes.chunks_exact(leaf_bytes).zip(out) {
        dst.write(hash_single_keyed(key, chunk));
    }
}

/// Hash a slice of contiguous fixed-size leaves into `out`.
#[inline]
pub(crate) fn hash_leaves_contiguous(
    key: &[u8; 32],
    bytes: &[u8],
    leaf_bytes: usize,
    out: &mut [Digest],
) {
    // SAFETY: `hash_leaves_contiguous_uninit` only writes initialized `Digest` values.
    let out_uninit = unsafe { crate::alloc_util::slice_as_uninit_mut(out) };
    hash_leaves_contiguous_uninit(key, bytes, leaf_bytes, out_uninit);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx512_nodes_and_leaves_match_reference_blake3_keyed() {
        let nkey = node_key();
        let children: Vec<Digest> = (0..74usize)
            .map(|i| {
                let mut d = [0u8; 32];
                for (j, b) in d.iter_mut().enumerate() {
                    *b = ((i * 37 + j * 13 + 7) & 0xff) as u8;
                }
                d
            })
            .collect();
        let mut actual = vec![[0u8; 32]; 37];
        hash_node_level(&nkey, &children, &mut actual);
        for (i, pair) in children.chunks_exact(2).enumerate() {
            let expected = hash_node_single(&nkey, &pair[0], &pair[1]);
            assert_eq!(actual[i], expected, "node {i}");
        }

        // Test various leaf sizes: 16, 32, 64, 96, 128, 192, 256, 512, 700, 1024, 2048
        for leaf_bytes in [16usize, 32, 64, 96, 128, 192, 256, 512, 700, 1024, 2048] {
            let lkey = derive_domain_key(b"castor/packet/v2", 16, leaf_bytes / 16);
            let count = 35;
            let data: Vec<u8> = (0..count * leaf_bytes)
                .map(|i| ((i * 131 + 17) & 0xff) as u8)
                .collect();
            let mut got = vec![[0u8; 32]; count];
            hash_leaves_contiguous(&lkey, &data, leaf_bytes, &mut got);
            for (i, leaf) in data.chunks_exact(leaf_bytes).enumerate() {
                let expected = hash_single_keyed(&lkey, leaf);
                assert_eq!(got[i], expected, "leaf_bytes={leaf_bytes}, i={i}");
            }
        }
    }
}
