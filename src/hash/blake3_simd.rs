//! 16-way AVX-512 Keyed BLAKE3 compression for Merkle leaves (<= 1024 B) and 64-byte nodes.
//!
//! Matches `blake3::Hasher::new_keyed(&key)` bit-for-bit on every input length.
//! For large leaves (> 1024 B), delegates directly to `blake3::Hasher::new_keyed`
//! on the contiguous raw byte slice, which activates `blake3`'s own internal 16-way AVX-512 chunk tree.

pub type Digest = [u8; 32];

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

/// Hash a single message using keyed BLAKE3.
#[inline]
fn hash_single_keyed(key: &[u8; 32], bytes: &[u8]) -> Digest {
    let mut hasher = blake3::Hasher::new_keyed(key);
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

/// Hash a single indexed internal node `(left || right || index_u64_le)` using keyed BLAKE3.
#[inline]
pub(crate) fn hash_node_indexed_single(
    key: &[u8; 32],
    left: &Digest,
    right: &Digest,
    index: u64,
) -> Digest {
    let mut block = [0u8; 72];
    block[..32].copy_from_slice(left);
    block[32..64].copy_from_slice(right);
    block[64..72].copy_from_slice(&index.to_le_bytes());
    hash_single_keyed(key, &block)
}

/// Hash a single indexed leaf `(payload || index_u64_le)` using keyed BLAKE3.
#[inline]
pub(crate) fn hash_leaf_indexed_single(key: &[u8; 32], payload: &[u8], index: u64) -> Digest {
    let mut hasher = blake3::Hasher::new_keyed(key);
    hasher.update(payload);
    hasher.update(&index.to_le_bytes());
    *hasher.finalize().as_bytes()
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

    /// Build 16-lane message block `[lo32(indices), hi32(indices), 0, ..., 0]` for an 8-byte u64 tail.
    #[inline(always)]
    unsafe fn index_tail_block(indices: [u64; 16]) -> [__m512i; 16] {
        let lo: [i32; 16] = core::array::from_fn(|i| indices[i] as u32 as i32);
        let hi: [i32; 16] = core::array::from_fn(|i| (indices[i] >> 32) as u32 as i32);
        unsafe {
            let z = _mm512_setzero_si512();
            [
                _mm512_loadu_si512(lo.as_ptr().cast()),
                _mm512_loadu_si512(hi.as_ptr().cast()),
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
            ]
        }
    }

    /// Hash 16 indexed 72-byte internal nodes `(left || right || index_u64_le)` in 2 compressions.
    #[inline]
    pub(crate) unsafe fn hash16_nodes_indexed(
        key_words: &[u32; 8],
        pairs: *const [Digest; 2],
        indices: [u64; 16],
        out: *mut Digest,
    ) {
        unsafe {
            let mut cv = core::array::from_fn(|i| _mm512_set1_epi32(key_words[i] as i32));
            let rows = core::array::from_fn(|i| _mm512_loadu_si512(pairs.add(i).cast()));
            let m0 = transpose_16x16_u32(rows);
            compress16_block(&mut cv, &m0, 64, KEYED_HASH | CHUNK_START);
            let m1 = index_tail_block(indices);
            compress16_block(&mut cv, &m1, 8, KEYED_HASH | CHUNK_END | ROOT);
            store_16_digests(cv, out);
        }
    }

    /// Hash 16 indexed single-chunk leaves `(payload || index_u64_le)` with `1 <= leaf_bytes <= 1016`.
    #[inline]
    pub(crate) unsafe fn hash16_leaves_ptrs_indexed(
        key_words: &[u32; 8],
        ptrs: [*const u8; 16],
        leaf_bytes: usize,
        indices: [u64; 16],
        out: *mut Digest,
    ) {
        debug_assert!(leaf_bytes > 0 && leaf_bytes + 8 <= 1024);
        let full_blocks = leaf_bytes / 64;
        let rem = leaf_bytes % 64;
        unsafe {
            let mut cv = core::array::from_fn(|i| _mm512_set1_epi32(key_words[i] as i32));
            for b in 0..full_blocks {
                let offset = b * 64;
                let rows = core::array::from_fn(|i| _mm512_loadu_si512(ptrs[i].add(offset).cast()));
                let m = transpose_16x16_u32(rows);
                let flags = KEYED_HASH | if b == 0 { CHUNK_START } else { 0 };
                compress16_block(&mut cv, &m, 64, flags);
            }
            if rem == 0 {
                // Fast path: 8-byte index forms its own clean final block (no transpose).
                let m = index_tail_block(indices);
                let flags =
                    KEYED_HASH | CHUNK_END | ROOT | if full_blocks == 0 { CHUNK_START } else { 0 };
                compress16_block(&mut cv, &m, 8, flags);
            } else if rem + 8 <= 64 {
                // Remaining payload bytes + 8-byte index fit in one final 64-byte block.
                let offset = full_blocks * 64;
                let mut tails = [[0u8; 64]; 16];
                for i in 0..16 {
                    core::ptr::copy_nonoverlapping(ptrs[i].add(offset), tails[i].as_mut_ptr(), rem);
                    tails[i][rem..rem + 8].copy_from_slice(&indices[i].to_le_bytes());
                }
                let rows = core::array::from_fn(|i| _mm512_loadu_si512(tails[i].as_ptr().cast()));
                let m = transpose_16x16_u32(rows);
                let flags =
                    KEYED_HASH | CHUNK_END | ROOT | if full_blocks == 0 { CHUNK_START } else { 0 };
                compress16_block(&mut cv, &m, (rem + 8) as u32, flags);
            } else {
                // `57 <= rem <= 63`: index splits across block `full_blocks` and a tiny final block.
                let offset = full_blocks * 64;
                let first_idx = 64 - rem;
                let second_idx = 8 - first_idx;
                let mut blk0 = [[0u8; 64]; 16];
                let mut blk1 = [[0u8; 64]; 16];
                for i in 0..16 {
                    let ib = indices[i].to_le_bytes();
                    core::ptr::copy_nonoverlapping(ptrs[i].add(offset), blk0[i].as_mut_ptr(), rem);
                    blk0[i][rem..64].copy_from_slice(&ib[..first_idx]);
                    blk1[i][..second_idx].copy_from_slice(&ib[first_idx..]);
                }
                let r0 = core::array::from_fn(|i| _mm512_loadu_si512(blk0[i].as_ptr().cast()));
                let m0 = transpose_16x16_u32(r0);
                let f0 = KEYED_HASH | if full_blocks == 0 { CHUNK_START } else { 0 };
                compress16_block(&mut cv, &m0, 64, f0);
                let r1 = core::array::from_fn(|i| _mm512_loadu_si512(blk1[i].as_ptr().cast()));
                let m1 = transpose_16x16_u32(r1);
                compress16_block(
                    &mut cv,
                    &m1,
                    second_idx as u32,
                    KEYED_HASH | CHUNK_END | ROOT,
                );
            }
            store_16_digests(cv, out);
        }
    }
}

/// Hash a contiguous level of `2 * out.len()` child digests with sequential parent indices
/// `base_index .. base_index + out.len()`.
#[inline]
pub(crate) fn hash_node_level_indexed_uninit(
    key: &[u8; 32],
    children: &[Digest],
    base_index: u64,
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
    let (pairs, out, tail_base) = {
        let key_words = key_to_words(key);
        let (p_chunks, p_tail) = pairs.as_chunks::<16>();
        let (o_chunks, o_tail) = out.as_chunks_mut::<16>();
        for (c, (p, o)) in p_chunks.iter().zip(o_chunks).enumerate() {
            let base = base_index + (c as u64) * 16;
            let idxs = core::array::from_fn(|i| base + i as u64);
            unsafe {
                avx512::hash16_nodes_indexed(&key_words, p.as_ptr(), idxs, o.as_mut_ptr().cast());
            }
        }
        (p_tail, o_tail, base_index + (p_chunks.len() as u64) * 16)
    };
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    )))]
    let tail_base = base_index;
    for (i, (pair, dst)) in pairs.iter().zip(out).enumerate() {
        dst.write(hash_node_indexed_single(
            key,
            &pair[0],
            &pair[1],
            tail_base + i as u64,
        ));
    }
}

/// Hash arbitrary indexed internal node pairs `(left, right, index)` (verifier path).
#[inline]
pub(crate) fn hash_node_pairs_indexed(
    key: &[u8; 32],
    pairs: &[[Digest; 2]],
    indices: &[u64],
    out: &mut [Digest],
) {
    debug_assert_eq!(pairs.len(), indices.len());
    debug_assert_eq!(pairs.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    let (pairs, indices, out) = {
        let key_words = key_to_words(key);
        let (p_chunks, p_tail) = pairs.as_chunks::<16>();
        let (i_chunks, i_tail) = indices.as_chunks::<16>();
        let (o_chunks, o_tail) = out.as_chunks_mut::<16>();
        for ((p, idx), o) in p_chunks.iter().zip(i_chunks).zip(o_chunks) {
            unsafe {
                avx512::hash16_nodes_indexed(&key_words, p.as_ptr(), *idx, o.as_mut_ptr());
            }
        }
        (p_tail, i_tail, o_tail)
    };
    for ((pair, &idx), dst) in pairs.iter().zip(indices).zip(out) {
        *dst = hash_node_indexed_single(key, &pair[0], &pair[1], idx);
    }
}

/// Hash contiguous fixed-size leaves with sequential indices `base_index .. base_index + out.len()`.
#[inline]
pub(crate) fn hash_leaves_contiguous_indexed_uninit(
    key: &[u8; 32],
    bytes: &[u8],
    leaf_bytes: usize,
    base_index: u64,
    out: &mut [core::mem::MaybeUninit<Digest>],
) {
    debug_assert_eq!(bytes.len(), leaf_bytes * out.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if leaf_bytes > 0 && leaf_bytes + 8 <= 1024 {
        let key_words = key_to_words(key);
        let (o_chunks, o_tail) = out.as_chunks_mut::<16>();
        let full = o_chunks.len() * 16;
        for (c, o) in o_chunks.iter_mut().enumerate() {
            let base_idx = base_index + (c as u64) * 16;
            let idxs = core::array::from_fn(|i| base_idx + i as u64);
            unsafe {
                let base_ptr = bytes.as_ptr().add(c * 16 * leaf_bytes);
                let ptrs = core::array::from_fn(|i| base_ptr.add(i * leaf_bytes));
                avx512::hash16_leaves_ptrs_indexed(
                    &key_words,
                    ptrs,
                    leaf_bytes,
                    idxs,
                    o.as_mut_ptr().cast(),
                );
            }
        }
        for (i, dst) in o_tail.iter_mut().enumerate() {
            let start = (full + i) * leaf_bytes;
            dst.write(hash_leaf_indexed_single(
                key,
                &bytes[start..start + leaf_bytes],
                base_index + (full + i) as u64,
            ));
        }
        return;
    }
    for (i, (chunk, dst)) in bytes.chunks_exact(leaf_bytes).zip(out).enumerate() {
        dst.write(hash_leaf_indexed_single(key, chunk, base_index + i as u64));
    }
}

/// Hash fixed-size leaves paired with arbitrary explicit indices (verifier path).
#[inline]
pub(crate) fn hash_leaves_indexed(
    key: &[u8; 32],
    bytes: &[u8],
    leaf_bytes: usize,
    indices: &[u64],
    out: &mut [Digest],
) {
    debug_assert_eq!(bytes.len(), leaf_bytes * indices.len());
    debug_assert_eq!(indices.len(), out.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if leaf_bytes > 0 && leaf_bytes + 8 <= 1024 {
        let key_words = key_to_words(key);
        let (i_chunks, i_tail) = indices.as_chunks::<16>();
        let (o_chunks, o_tail) = out.as_chunks_mut::<16>();
        let full = i_chunks.len() * 16;
        for (c, (idxs, o)) in i_chunks.iter().zip(o_chunks).enumerate() {
            unsafe {
                let base_ptr = bytes.as_ptr().add(c * 16 * leaf_bytes);
                let ptrs = core::array::from_fn(|i| base_ptr.add(i * leaf_bytes));
                avx512::hash16_leaves_ptrs_indexed(
                    &key_words,
                    ptrs,
                    leaf_bytes,
                    *idxs,
                    o.as_mut_ptr(),
                );
            }
        }
        for (i, (&idx, dst)) in i_tail.iter().zip(o_tail).enumerate() {
            let start = (full + i) * leaf_bytes;
            *dst = hash_leaf_indexed_single(key, &bytes[start..start + leaf_bytes], idx);
        }
        return;
    }
    for ((chunk, &idx), dst) in bytes.chunks_exact(leaf_bytes).zip(indices).zip(out) {
        *dst = hash_leaf_indexed_single(key, chunk, idx);
    }
}
