//! Native split bit-plane SoA QA CRT encoder with L2-resident tiling and fused Merkle commitment.

use core::any::TypeId;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{AlignedBuf, stream_copy_bytes, stream_fence, write_slice};
use crate::blake3_simd::node_key;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
use crate::field::F4Poly128;
use crate::field::{BinaryField, EmbedInto};
use crate::merkle::{DEFAULT_SUBTREE_LOG, MerkleTree, hash_and_build_subtree, leaf_key};

// ============================================================================
// Portable & AVX-512 SoA Radix-8 / Radix-4 / Radix-2 QA CRT Transforms
// ============================================================================

/// Forward QA butterfly `(x, y) -> (x + ωy, x + ω²y)`.
#[inline(always)]
fn butterfly_t_scalar<T: BinaryField>(x: &mut T, y: &mut T) {
    let wy = y.mul_omega();
    let x_new = *x + wy;
    let y_new = x_new + *y;
    *x = x_new;
    *y = y_new;
}

/// Inverse QA butterfly `(x, y) -> (x + ω(x + y), x + y)`.
#[inline(always)]
fn butterfly_u_scalar<T: BinaryField>(x: &mut T, y: &mut T) {
    let sum = *x + *y;
    *x += sum.mul_omega();
    *y = sum;
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
mod avx512_qa {
    use core::arch::x86_64::*;

    #[cfg(all(test, target_feature = "vpclmulqdq"))]
    use crate::field::simd::avx512::mul_128x4;
    use crate::field::simd::avx512_soa::{
        Soa512, aos_to_soa_32, aos_to_soa_64, aos_to_soa_128, butterfly_t_radix4_soa,
        butterfly_t_soa, butterfly_u_radix4_soa, butterfly_u_soa, soa_to_aos_32, soa_to_aos_64,
        soa_to_aos_128,
    };
    #[cfg(target_feature = "avx512vbmi")]
    use crate::field::simd::avx512_soa::{aos_to_soa_16, soa_to_aos_16};
    use crate::field::{BinaryField, F4Poly128};

    /// `Soa512` radix-8 forward butterfly (3 layers in 16 ZMM registers, zero spills).
    #[inline(always)]
    pub(crate) unsafe fn butterfly_t_radix8_soa(x: &mut [Soa512; 8]) {
        unsafe {
            // Layer +2 (stride 4)
            let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
            butterfly_t_soa(x0, x4);
            butterfly_t_soa(x1, x5);
            butterfly_t_soa(x2, x6);
            butterfly_t_soa(x3, x7);
            // Layers +1 and +0
            butterfly_t_radix4_soa(x0, x1, x2, x3);
            butterfly_t_radix4_soa(x4, x5, x6, x7);
        }
    }

    /// `Soa512` radix-8 inverse butterfly (3 layers in 16 ZMM registers, zero spills).
    #[inline(always)]
    pub(crate) unsafe fn butterfly_u_radix8_soa(x: &mut [Soa512; 8]) {
        unsafe {
            let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
            butterfly_u_radix4_soa(x0, x1, x2, x3);
            butterfly_u_radix4_soa(x4, x5, x6, x7);
            butterfly_u_soa(x0, x4);
            butterfly_u_soa(x1, x5);
            butterfly_u_soa(x2, x6);
            butterfly_u_soa(x3, x7);
        }
    }

    /// Convert a 128-byte AoS chunk of `T` into `Soa512` `(A, B)`.
    #[inline(always)]
    pub(crate) unsafe fn load_soa512<T: BinaryField>(ptr: *const u8) -> Soa512 {
        unsafe {
            let v0 = _mm512_loadu_si512(ptr.cast());
            let v1 = _mm512_loadu_si512(ptr.add(64).cast());
            match T::NUM_BYTES {
                16 => aos_to_soa_128(v0, v1),
                8 => aos_to_soa_64(v0, v1),
                4 => aos_to_soa_32(v0, v1),
                #[cfg(target_feature = "avx512vbmi")]
                2 => aos_to_soa_16(v0, v1),
                _ => unreachable!(),
            }
        }
    }

    /// Convert `Soa512` `(A, B)` back into a 128-byte AoS chunk of `T` and store.
    #[inline(always)]
    pub(crate) unsafe fn store_soa512<T: BinaryField>(ptr: *mut u8, s: Soa512) {
        unsafe {
            let (v0, v1) = match T::NUM_BYTES {
                16 => soa_to_aos_128(s),
                8 => soa_to_aos_64(s),
                4 => soa_to_aos_32(s),
                #[cfg(target_feature = "avx512vbmi")]
                2 => soa_to_aos_16(s),
                _ => unreachable!(),
            };
            _mm512_storeu_si512(ptr.cast(), v0);
            _mm512_storeu_si512(ptr.add(64).cast(), v1);
        }
    }

    /// Load a raw `Soa512` (already in SoA layout, 128 bytes = 2 ZMMs).
    #[inline(always)]
    pub(crate) unsafe fn load_raw_soa512(ptr: *const u8) -> Soa512 {
        unsafe {
            (
                _mm512_loadu_si512(ptr.cast()),
                _mm512_loadu_si512(ptr.add(64).cast()),
            )
        }
    }

    /// Store a raw `Soa512` (in SoA layout, 128 bytes = 2 ZMMs).
    #[inline(always)]
    pub(crate) unsafe fn store_raw_soa512(ptr: *mut u8, s: Soa512) {
        unsafe {
            _mm512_storeu_si512(ptr.cast(), s.0);
            _mm512_storeu_si512(ptr.add(64).cast(), s.1);
        }
    }

    /// Convert a contiguous slice of `n_cols` columns (each `col_bytes` bytes, multiple of 128)
    /// between AoS and SoA in place.
    #[inline]
    pub(crate) unsafe fn convert_aos_to_soa_inplace<T: BinaryField>(buf: &mut [u8]) {
        debug_assert_eq!(buf.len() % 128, 0);
        let ptr = buf.as_mut_ptr();
        let mut off = 0;
        let len = buf.len();
        unsafe {
            while off < len {
                let s = load_soa512::<T>(ptr.add(off));
                store_raw_soa512(ptr.add(off), s);
                off += 128;
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn convert_soa_to_aos_inplace<T: BinaryField>(buf: &mut [u8]) {
        debug_assert_eq!(buf.len() % 128, 0);
        let ptr = buf.as_mut_ptr();
        let mut off = 0;
        let len = buf.len();
        unsafe {
            while off < len {
                let s = load_raw_soa512(ptr.add(off));
                store_soa512::<T>(ptr.add(off), s);
                off += 128;
            }
        }
    }

    /// In-place forward or inverse QA CRT on a buffer ALREADY in `Soa512` layout.
    /// `n_cols` is a power of 2; each column is `col_bytes` bytes (a multiple of 128).
    ///
    /// Uses Radix-8 (3 layers/pass) with Radix-4 / Radix-2 remainder, giving 3× less cache
    /// traffic and 0 AoS↔SoA overhead across all layers.
    pub(crate) unsafe fn transform_soa_raw<const FORWARD: bool>(
        buf: &mut [u8],
        n_cols: usize,
        col_bytes: usize,
    ) {
        debug_assert!(n_cols.is_power_of_two());
        debug_assert_eq!(col_bytes % 128, 0);
        debug_assert_eq!(buf.len(), n_cols * col_bytes);
        if n_cols <= 1 {
            return;
        }
        let log_n = n_cols.ilog2() as usize;
        let base_ptr = buf.as_mut_ptr();

        // Single-pass L1-fused Radix-16 (Radix-8 + Radix-2) when operating on 16 large
        // super-columns (e.g. `k = 30` 8 MiB tiles split into 16 × 512 KiB subtrees),
        // cutting DRAM traffic by 2×–4× without changing any arithmetic order.
        if n_cols == 16 && col_bytes > 4096 {
            let mut off = 0;
            while off < col_bytes {
                unsafe {
                    let mut x_lo = [
                        load_raw_soa512(base_ptr.add(off)),
                        load_raw_soa512(base_ptr.add(col_bytes + off)),
                        load_raw_soa512(base_ptr.add(2 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(3 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(4 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(5 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(6 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(7 * col_bytes + off)),
                    ];
                    let mut x_hi = [
                        load_raw_soa512(base_ptr.add(8 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(9 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(10 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(11 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(12 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(13 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(14 * col_bytes + off)),
                        load_raw_soa512(base_ptr.add(15 * col_bytes + off)),
                    ];
                    if FORWARD {
                        butterfly_t_radix8_soa(&mut x_lo);
                        butterfly_t_radix8_soa(&mut x_hi);
                        for k in 0..8 {
                            butterfly_t_soa(&mut x_lo[k], &mut x_hi[k]);
                        }
                    } else {
                        butterfly_u_radix8_soa(&mut x_lo);
                        butterfly_u_radix8_soa(&mut x_hi);
                        for k in 0..8 {
                            butterfly_u_soa(&mut x_lo[k], &mut x_hi[k]);
                        }
                    }
                    for k in 0..8 {
                        store_raw_soa512(base_ptr.add(k * col_bytes + off), x_lo[k]);
                        store_raw_soa512(base_ptr.add((k + 8) * col_bytes + off), x_hi[k]);
                    }
                }
                off += 128;
            }
            return;
        }

        let mut layer = 0;

        while layer + 3 <= log_n {
            let stride = 1usize << layer;
            let step = stride << 3;
            let stride_bytes = stride * col_bytes;
            let mut blk = 0;
            while blk < n_cols {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add((blk + j) * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x = [
                                load_raw_soa512(p.add(off)),
                                load_raw_soa512(p.add(stride_bytes + off)),
                                load_raw_soa512(p.add(2 * stride_bytes + off)),
                                load_raw_soa512(p.add(3 * stride_bytes + off)),
                                load_raw_soa512(p.add(4 * stride_bytes + off)),
                                load_raw_soa512(p.add(5 * stride_bytes + off)),
                                load_raw_soa512(p.add(6 * stride_bytes + off)),
                                load_raw_soa512(p.add(7 * stride_bytes + off)),
                            ];
                            if FORWARD {
                                butterfly_t_radix8_soa(&mut x);
                            } else {
                                butterfly_u_radix8_soa(&mut x);
                            }
                            store_raw_soa512(p.add(off), x[0]);
                            store_raw_soa512(p.add(stride_bytes + off), x[1]);
                            store_raw_soa512(p.add(2 * stride_bytes + off), x[2]);
                            store_raw_soa512(p.add(3 * stride_bytes + off), x[3]);
                            store_raw_soa512(p.add(4 * stride_bytes + off), x[4]);
                            store_raw_soa512(p.add(5 * stride_bytes + off), x[5]);
                            store_raw_soa512(p.add(6 * stride_bytes + off), x[6]);
                            store_raw_soa512(p.add(7 * stride_bytes + off), x[7]);
                        }
                        off += 128;
                    }
                }
                blk += step;
            }
            layer += 3;
        }

        if layer + 2 <= log_n {
            let stride = 1usize << layer;
            let step = stride << 2;
            let stride_bytes = stride * col_bytes;
            let mut blk = 0;
            while blk < n_cols {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add((blk + j) * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x0 = load_raw_soa512(p.add(off));
                            let mut x1 = load_raw_soa512(p.add(stride_bytes + off));
                            let mut x2 = load_raw_soa512(p.add(2 * stride_bytes + off));
                            let mut x3 = load_raw_soa512(p.add(3 * stride_bytes + off));
                            if FORWARD {
                                butterfly_t_radix4_soa(&mut x0, &mut x1, &mut x2, &mut x3);
                            } else {
                                butterfly_u_radix4_soa(&mut x0, &mut x1, &mut x2, &mut x3);
                            }
                            store_raw_soa512(p.add(off), x0);
                            store_raw_soa512(p.add(stride_bytes + off), x1);
                            store_raw_soa512(p.add(2 * stride_bytes + off), x2);
                            store_raw_soa512(p.add(3 * stride_bytes + off), x3);
                        }
                        off += 128;
                    }
                }
                blk += step;
            }
            layer += 2;
        }

        if layer < log_n {
            let stride = 1usize << layer;
            let step = stride << 1;
            let stride_bytes = stride * col_bytes;
            let mut blk = 0;
            while blk < n_cols {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add((blk + j) * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x0 = load_raw_soa512(p.add(off));
                            let mut x1 = load_raw_soa512(p.add(stride_bytes + off));
                            if FORWARD {
                                butterfly_t_soa(&mut x0, &mut x1);
                            } else {
                                butterfly_u_soa(&mut x0, &mut x1);
                            }
                            store_raw_soa512(p.add(off), x0);
                            store_raw_soa512(p.add(stride_bytes + off), x1);
                        }
                        off += 128;
                    }
                }
                blk += step;
            }
        }
    }

    /// Same as `transform_soa_raw`, but converts SoA -> AoS on the final pass directly as it stores!
    pub(crate) unsafe fn transform_soa_to_aos_final<T: BinaryField, const FORWARD: bool>(
        buf: &mut [u8],
        n_cols: usize,
        col_bytes: usize,
    ) {
        debug_assert!(n_cols.is_power_of_two());
        debug_assert_eq!(col_bytes % 128, 0);
        debug_assert_eq!(buf.len(), n_cols * col_bytes);
        if n_cols <= 1 {
            unsafe { convert_soa_to_aos_inplace::<T>(buf) };
            return;
        }
        let log_n = n_cols.ilog2() as usize;
        let base_ptr = buf.as_mut_ptr();
        let mut layer = 0;

        // Run all passes strictly before the final pass in raw SoA.
        while layer + 3 < log_n {
            let stride = 1usize << layer;
            let step = stride << 3;
            let stride_bytes = stride * col_bytes;
            let mut blk = 0;
            while blk < n_cols {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add((blk + j) * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x = [
                                load_raw_soa512(p.add(off)),
                                load_raw_soa512(p.add(stride_bytes + off)),
                                load_raw_soa512(p.add(2 * stride_bytes + off)),
                                load_raw_soa512(p.add(3 * stride_bytes + off)),
                                load_raw_soa512(p.add(4 * stride_bytes + off)),
                                load_raw_soa512(p.add(5 * stride_bytes + off)),
                                load_raw_soa512(p.add(6 * stride_bytes + off)),
                                load_raw_soa512(p.add(7 * stride_bytes + off)),
                            ];
                            if FORWARD {
                                butterfly_t_radix8_soa(&mut x);
                            } else {
                                butterfly_u_radix8_soa(&mut x);
                            }
                            store_raw_soa512(p.add(off), x[0]);
                            store_raw_soa512(p.add(stride_bytes + off), x[1]);
                            store_raw_soa512(p.add(2 * stride_bytes + off), x[2]);
                            store_raw_soa512(p.add(3 * stride_bytes + off), x[3]);
                            store_raw_soa512(p.add(4 * stride_bytes + off), x[4]);
                            store_raw_soa512(p.add(5 * stride_bytes + off), x[5]);
                            store_raw_soa512(p.add(6 * stride_bytes + off), x[6]);
                            store_raw_soa512(p.add(7 * stride_bytes + off), x[7]);
                        }
                        off += 128;
                    }
                }
                blk += step;
            }
            layer += 3;
        }

        // Final pass: 1, 2, or 3 layers left — store directly in AoS!
        let rem = log_n - layer;
        let stride = 1usize << layer;
        let stride_bytes = stride * col_bytes;
        match rem {
            3 => {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add(j * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x = [
                                load_raw_soa512(p.add(off)),
                                load_raw_soa512(p.add(stride_bytes + off)),
                                load_raw_soa512(p.add(2 * stride_bytes + off)),
                                load_raw_soa512(p.add(3 * stride_bytes + off)),
                                load_raw_soa512(p.add(4 * stride_bytes + off)),
                                load_raw_soa512(p.add(5 * stride_bytes + off)),
                                load_raw_soa512(p.add(6 * stride_bytes + off)),
                                load_raw_soa512(p.add(7 * stride_bytes + off)),
                            ];
                            if FORWARD {
                                butterfly_t_radix8_soa(&mut x);
                            } else {
                                butterfly_u_radix8_soa(&mut x);
                            }
                            store_soa512::<T>(p.add(off), x[0]);
                            store_soa512::<T>(p.add(stride_bytes + off), x[1]);
                            store_soa512::<T>(p.add(2 * stride_bytes + off), x[2]);
                            store_soa512::<T>(p.add(3 * stride_bytes + off), x[3]);
                            store_soa512::<T>(p.add(4 * stride_bytes + off), x[4]);
                            store_soa512::<T>(p.add(5 * stride_bytes + off), x[5]);
                            store_soa512::<T>(p.add(6 * stride_bytes + off), x[6]);
                            store_soa512::<T>(p.add(7 * stride_bytes + off), x[7]);
                        }
                        off += 128;
                    }
                }
            }
            2 => {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add(j * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x0 = load_raw_soa512(p.add(off));
                            let mut x1 = load_raw_soa512(p.add(stride_bytes + off));
                            let mut x2 = load_raw_soa512(p.add(2 * stride_bytes + off));
                            let mut x3 = load_raw_soa512(p.add(3 * stride_bytes + off));
                            if FORWARD {
                                butterfly_t_radix4_soa(&mut x0, &mut x1, &mut x2, &mut x3);
                            } else {
                                butterfly_u_radix4_soa(&mut x0, &mut x1, &mut x2, &mut x3);
                            }
                            store_soa512::<T>(p.add(off), x0);
                            store_soa512::<T>(p.add(stride_bytes + off), x1);
                            store_soa512::<T>(p.add(2 * stride_bytes + off), x2);
                            store_soa512::<T>(p.add(3 * stride_bytes + off), x3);
                        }
                        off += 128;
                    }
                }
            }
            1 => {
                for j in 0..stride {
                    let p = unsafe { base_ptr.add(j * col_bytes) };
                    let mut off = 0;
                    while off < col_bytes {
                        unsafe {
                            let mut x0 = load_raw_soa512(p.add(off));
                            let mut x1 = load_raw_soa512(p.add(stride_bytes + off));
                            if FORWARD {
                                butterfly_t_soa(&mut x0, &mut x1);
                            } else {
                                butterfly_u_soa(&mut x0, &mut x1);
                            }
                            store_soa512::<T>(p.add(off), x0);
                            store_soa512::<T>(p.add(stride_bytes + off), x1);
                        }
                        off += 128;
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    // ------------------------------------------------------------------------
    // 64-byte column SoA256 path (for `F4Poly16, rows = 32` or `F4Poly32, rows = 16`, etc.)
    // ------------------------------------------------------------------------

    type Soa256 = (__m256i, __m256i);

    #[inline(always)]
    unsafe fn butterfly_t_soa256(x: &mut Soa256, y: &mut Soa256) {
        unsafe {
            let (xa, xb) = *x;
            let (ya, yb) = *y;
            x.0 = _mm256_xor_si256(xa, yb);
            x.1 = _mm256_ternarylogic_epi64::<0x96>(xb, ya, yb);
            y.0 = _mm256_ternarylogic_epi64::<0x96>(xa, ya, yb);
            y.1 = _mm256_xor_si256(xb, ya);
        }
    }

    #[inline(always)]
    unsafe fn butterfly_u_soa256(x: &mut Soa256, y: &mut Soa256) {
        unsafe {
            let (xa, xb) = *x;
            let (ya, yb) = *y;
            y.0 = _mm256_xor_si256(xa, ya);
            y.1 = _mm256_xor_si256(xb, yb);
            x.0 = _mm256_ternarylogic_epi64::<0x96>(xa, xb, yb);
            x.1 = _mm256_ternarylogic_epi64::<0x96>(xa, ya, yb);
        }
    }

    #[inline(always)]
    unsafe fn butterfly_t_radix4_soa256(
        x0: &mut Soa256,
        x1: &mut Soa256,
        x2: &mut Soa256,
        x3: &mut Soa256,
    ) {
        unsafe {
            butterfly_t_soa256(x0, x2);
            butterfly_t_soa256(x1, x3);
            butterfly_t_soa256(x0, x1);
            butterfly_t_soa256(x2, x3);
        }
    }

    #[inline(always)]
    unsafe fn butterfly_u_radix4_soa256(
        x0: &mut Soa256,
        x1: &mut Soa256,
        x2: &mut Soa256,
        x3: &mut Soa256,
    ) {
        unsafe {
            butterfly_u_soa256(x0, x1);
            butterfly_u_soa256(x2, x3);
            butterfly_u_soa256(x0, x2);
            butterfly_u_soa256(x1, x3);
        }
    }

    #[inline(always)]
    unsafe fn load_raw_soa256(ptr: *const u8) -> Soa256 {
        unsafe {
            (
                _mm256_loadu_si256(ptr.cast()),
                _mm256_loadu_si256(ptr.add(32).cast()),
            )
        }
    }

    #[inline(always)]
    unsafe fn store_raw_soa256(ptr: *mut u8, s: Soa256) {
        unsafe {
            _mm256_storeu_si256(ptr.cast(), s.0);
            _mm256_storeu_si256(ptr.add(32).cast(), s.1);
        }
    }

    #[inline(always)]
    unsafe fn load_aos_to_soa256<T: BinaryField>(ptr: *const u8) -> Soa256 {
        unsafe {
            let v = _mm512_loadu_si512(ptr.cast());
            let perm = match T::NUM_BYTES {
                16 => {
                    // 4 x 128-bit: a0,a1,a2,a3 in low 256, b0,b1,b2,b3 in high 256
                    let idx = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
                    _mm512_permutexvar_epi64(idx, v)
                }
                8 => {
                    let idx =
                        _mm512_set_epi32(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0);
                    _mm512_permutexvar_epi32(idx, v)
                }
                4 => {
                    const IDX: [u16; 32] = {
                        let mut a = [0u16; 32];
                        let mut i = 0;
                        while i < 16 {
                            a[i] = (2 * i) as u16;
                            a[16 + i] = (2 * i + 1) as u16;
                            i += 1;
                        }
                        a
                    };
                    _mm512_permutexvar_epi16(_mm512_loadu_si512(IDX.as_ptr().cast()), v)
                }
                #[cfg(target_feature = "avx512vbmi")]
                2 => {
                    const IDX: [u8; 64] = {
                        let mut a = [0u8; 64];
                        let mut i = 0;
                        while i < 32 {
                            a[i] = (2 * i) as u8;
                            a[32 + i] = (2 * i + 1) as u8;
                            i += 1;
                        }
                        a
                    };
                    _mm512_permutexvar_epi8(_mm512_loadu_si512(IDX.as_ptr().cast()), v)
                }
                _ => unreachable!(),
            };
            (
                _mm512_castsi512_si256(perm),
                _mm512_extracti64x4_epi64::<1>(perm),
            )
        }
    }

    #[inline(always)]
    unsafe fn store_soa256_to_aos<T: BinaryField>(ptr: *mut u8, s: Soa256) {
        unsafe {
            let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s.0), s.1);
            let aos = match T::NUM_BYTES {
                16 => {
                    let idx = _mm512_set_epi64(7, 3, 6, 2, 5, 1, 4, 0);
                    _mm512_permutexvar_epi64(idx, v)
                }
                8 => {
                    let idx =
                        _mm512_set_epi32(15, 7, 14, 6, 13, 5, 12, 4, 11, 3, 10, 2, 9, 1, 8, 0);
                    _mm512_permutexvar_epi32(idx, v)
                }
                4 => {
                    const IDX: [u16; 32] = {
                        let mut a = [0u16; 32];
                        let mut i = 0;
                        while i < 16 {
                            a[2 * i] = i as u16;
                            a[2 * i + 1] = (16 + i) as u16;
                            i += 1;
                        }
                        a
                    };
                    _mm512_permutexvar_epi16(_mm512_loadu_si512(IDX.as_ptr().cast()), v)
                }
                #[cfg(target_feature = "avx512vbmi")]
                2 => {
                    const IDX: [u8; 64] = {
                        let mut a = [0u8; 64];
                        let mut i = 0;
                        while i < 32 {
                            a[2 * i] = i as u8;
                            a[2 * i + 1] = (32 + i) as u8;
                            i += 1;
                        }
                        a
                    };
                    _mm512_permutexvar_epi8(_mm512_loadu_si512(IDX.as_ptr().cast()), v)
                }
                _ => unreachable!(),
            };
            _mm512_storeu_si512(ptr.cast(), aos);
        }
    }

    pub(crate) unsafe fn transform_aos_64b<T: BinaryField, const FORWARD: bool>(
        buf: &mut [u8],
        n_cols: usize,
    ) {
        debug_assert!(n_cols.is_power_of_two());
        debug_assert_eq!(buf.len(), n_cols * 64);
        if n_cols <= 1 {
            return;
        }
        let ptr = buf.as_mut_ptr();
        unsafe {
            for c in 0..n_cols {
                let s = load_aos_to_soa256::<T>(ptr.add(c * 64));
                store_raw_soa256(ptr.add(c * 64), s);
            }
            let log_n = n_cols.ilog2() as usize;
            let mut layer = 0;
            while layer + 2 <= log_n {
                let stride = 1usize << layer;
                let step = stride << 2;
                let sb = stride * 64;
                let mut blk = 0;
                while blk < n_cols {
                    for j in 0..stride {
                        let p = ptr.add((blk + j) * 64);
                        let mut x0 = load_raw_soa256(p);
                        let mut x1 = load_raw_soa256(p.add(sb));
                        let mut x2 = load_raw_soa256(p.add(2 * sb));
                        let mut x3 = load_raw_soa256(p.add(3 * sb));
                        if FORWARD {
                            butterfly_t_radix4_soa256(&mut x0, &mut x1, &mut x2, &mut x3);
                        } else {
                            butterfly_u_radix4_soa256(&mut x0, &mut x1, &mut x2, &mut x3);
                        }
                        store_raw_soa256(p, x0);
                        store_raw_soa256(p.add(sb), x1);
                        store_raw_soa256(p.add(2 * sb), x2);
                        store_raw_soa256(p.add(3 * sb), x3);
                    }
                    blk += step;
                }
                layer += 2;
            }
            if layer < log_n {
                let stride = 1usize << layer;
                let sb = stride * 64;
                for j in 0..stride {
                    let p = ptr.add(j * 64);
                    let mut x0 = load_raw_soa256(p);
                    let mut x1 = load_raw_soa256(p.add(sb));
                    if FORWARD {
                        butterfly_t_soa256(&mut x0, &mut x1);
                    } else {
                        butterfly_u_soa256(&mut x0, &mut x1);
                    }
                    store_raw_soa256(p, x0);
                    store_raw_soa256(p.add(sb), x1);
                }
            }
            for c in 0..n_cols {
                let s = load_raw_soa256(ptr.add(c * 64));
                store_soa256_to_aos::<T>(ptr.add(c * 64), s);
            }
        }
    }

    /// Fast AVX-512 single-column (`width == 1`) transform on `F4Poly128` (`n >= 16`).
    ///
    /// Bottom 3 layers (`stride = 1, 2, 4`) use AVX-512 SoA shuffles; upper layers (`stride >= 8`,
    /// 128-byte aligned groups of 8 elements) run in pure `Soa512` Radix-8 (L1-blocked on the
    /// bottom 10 layers if `n > 1024`).
    pub(crate) unsafe fn transform_width1_128<const FORWARD: bool>(values: &mut [F4Poly128]) {
        let n = values.len();
        debug_assert!(n.is_power_of_two() && n >= 16);
        let ptr = values.as_mut_ptr().cast::<u8>();
        let log_n = n.ilog2() as usize;

        // Bottom 3 layers (`stride = 1, 2, 4`) in 16-element (256-byte) blocks.
        // We keep the 16 elements in 2 Soa512 pairs `(s_lo, s_hi)` where each holds 8 elements.
        unsafe {
            // Layer 0 (stride 1): deinterleave 16 elements into even[0..8] and odd[0..8]
            let idx_even_lo = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd_lo = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
            let idx_inter0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
            let idx_inter1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);

            let mut blk = 0;
            while blk < n {
                let p = ptr.add(blk * 16);
                let z0 = _mm512_loadu_si512(p.cast());
                let z1 = _mm512_loadu_si512(p.add(64).cast());
                let z2 = _mm512_loadu_si512(p.add(128).cast());
                let z3 = _mm512_loadu_si512(p.add(192).cast());

                // Layer 0 (stride 1)
                let e0 = _mm512_permutex2var_epi64(z0, idx_even_lo, z1);
                let o0 = _mm512_permutex2var_epi64(z0, idx_odd_lo, z1);
                let e1 = _mm512_permutex2var_epi64(z2, idx_even_lo, z3);
                let o1 = _mm512_permutex2var_epi64(z2, idx_odd_lo, z3);
                let mut se = aos_to_soa_128(e0, e1);
                let mut so = aos_to_soa_128(o0, o1);
                if FORWARD {
                    butterfly_t_soa(&mut se, &mut so);
                } else {
                    butterfly_u_soa(&mut se, &mut so);
                }
                let (ne0, ne1) = soa_to_aos_128(se);
                let (no0, no1) = soa_to_aos_128(so);
                let z0 = _mm512_permutex2var_epi64(ne0, idx_inter0, no0);
                let z1 = _mm512_permutex2var_epi64(ne0, idx_inter1, no0);
                let z2 = _mm512_permutex2var_epi64(ne1, idx_inter0, no1);
                let z3 = _mm512_permutex2var_epi64(ne1, idx_inter1, no1);

                // Layer 1 (stride 2): low/high 256-bit halves of each ZMM
                let lo0 = _mm512_shuffle_i64x2::<0x44>(z0, z1);
                let hi0 = _mm512_shuffle_i64x2::<0xee>(z0, z1);
                let lo1 = _mm512_shuffle_i64x2::<0x44>(z2, z3);
                let hi1 = _mm512_shuffle_i64x2::<0xee>(z2, z3);
                let mut slo = aos_to_soa_128(lo0, lo1);
                let mut shi = aos_to_soa_128(hi0, hi1);
                if FORWARD {
                    butterfly_t_soa(&mut slo, &mut shi);
                } else {
                    butterfly_u_soa(&mut slo, &mut shi);
                }
                let (nlo0, nlo1) = soa_to_aos_128(slo);
                let (nhi0, nhi1) = soa_to_aos_128(shi);
                let z0 = _mm512_shuffle_i64x2::<0x44>(nlo0, nhi0);
                let z1 = _mm512_shuffle_i64x2::<0xee>(nlo0, nhi0);
                let z2 = _mm512_shuffle_i64x2::<0x44>(nlo1, nhi1);
                let z3 = _mm512_shuffle_i64x2::<0xee>(nlo1, nhi1);

                // Layer 2 (stride 4): (z0, z2) vs (z1, z3)
                let mut s0 = aos_to_soa_128(z0, z2);
                let mut s1 = aos_to_soa_128(z1, z3);
                if FORWARD {
                    butterfly_t_soa(&mut s0, &mut s1);
                } else {
                    butterfly_u_soa(&mut s0, &mut s1);
                }
                let (r0, r2) = soa_to_aos_128(s0);
                let (r1, r3) = soa_to_aos_128(s1);
                // Store directly in SoA layout for layers 3..log_n!
                // Wait: r0=[0..4], r1=[4..8] -> aos_to_soa_128(r0, r1) is SoA for [0..8]!
                // r2=[8..12], r3=[12..16] -> aos_to_soa_128(r2, r3) is SoA for [8..16]!
                store_raw_soa512(p, aos_to_soa_128(r0, r1));
                store_raw_soa512(p.add(128), aos_to_soa_128(r2, r3));

                blk += 16;
            }

            // Now the buffer is `n / 8` blocks of 128-byte `Soa512`!
            // Run remaining `log_n - 3` layers and convert back to AoS on the final pass!
            let bytes = core::slice::from_raw_parts_mut(ptr, n * 16);
            if log_n > 3 {
                transform_soa_to_aos_final::<F4Poly128, FORWARD>(bytes, n / 8, 128);
            } else {
                convert_soa_to_aos_inplace::<F4Poly128>(bytes);
            }
        }
    }

    /// Elementwise product `dst[i] = src[i] * mult[i]` for `F4Poly128` using 4-wide `VPCLMULQDQ`.
    #[cfg(all(test, target_feature = "vpclmulqdq"))]
    #[inline]
    pub(crate) unsafe fn mul_slice_128(
        src: &[F4Poly128],
        mult: &[F4Poly128],
        dst: &mut [F4Poly128],
    ) {
        let (sc, st) = src.as_chunks::<4>();
        let (mc, mt) = mult.as_chunks::<4>();
        let (dc, dt) = dst.as_chunks_mut::<4>();
        unsafe {
            for ((s, m), d) in sc.iter().zip(mc).zip(dc) {
                let a = _mm512_loadu_si512(s.as_ptr().cast());
                let b = _mm512_loadu_si512(m.as_ptr().cast());
                let p = mul_128x4(a, b);
                _mm512_storeu_si512(d.as_mut_ptr().cast(), p);
            }
        }
        for ((&s, &m), d) in st.iter().zip(mt).zip(dt) {
            *d = s * m;
        }
    }

    /// Check whether `T` supports 128-byte `Soa512` AVX-512 conversion.
    #[inline(always)]
    pub(crate) fn supports_soa<T: BinaryField>() -> bool {
        #[cfg(target_feature = "avx512vbmi")]
        {
            matches!(T::NUM_BYTES, 2 | 4 | 8 | 16)
        }
        #[cfg(not(target_feature = "avx512vbmi"))]
        {
            matches!(T::NUM_BYTES, 4 | 8 | 16)
        }
    }
}

/// Portable scalar fallback for QA CRT on `n_cols` columns of width `width`.
fn transform_scalar<T: BinaryField, const FORWARD: bool>(values: &mut [T], width: usize) {
    assert!(width > 0 && values.len().is_multiple_of(width));
    let n = values.len() / width;
    assert!(n.is_power_of_two());
    let log_n = n.ilog2() as usize;
    for layer in 0..log_n {
        let stride = 1usize << layer;
        let step = stride << 1;
        let stride_elems = stride * width;
        for blk in (0..n).step_by(step) {
            for j in 0..stride {
                let base = (blk + j) * width;
                let (left, right) = values.split_at_mut(base + stride_elems);
                let lo = &mut left[base..base + width];
                let hi = &mut right[..width];
                if FORWARD {
                    for (a, b) in lo.iter_mut().zip(hi) {
                        butterfly_t_scalar(a, b);
                    }
                } else {
                    for (a, b) in lo.iter_mut().zip(hi) {
                        butterfly_u_scalar(a, b);
                    }
                }
            }
        }
    }
}

/// Dispatch in-place forward or inverse QA CRT on a single contiguous buffer.
fn transform_dispatch<T: BinaryField, const FORWARD: bool>(values: &mut [T], width: usize) {
    assert!(width > 0 && values.len().is_multiple_of(width));
    let n = values.len() / width;
    assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    {
        let col_bytes = width * T::NUM_BYTES;
        if avx512_qa::supports_soa::<T>() && col_bytes.is_multiple_of(128) {
            let bytes = T::as_bytes_mut(values);
            unsafe {
                avx512_qa::convert_aos_to_soa_inplace::<T>(bytes);
                avx512_qa::transform_soa_to_aos_final::<T, FORWARD>(bytes, n, col_bytes);
            }
            return;
        }
        if avx512_qa::supports_soa::<T>() && col_bytes == 64 {
            let bytes = T::as_bytes_mut(values);
            unsafe {
                avx512_qa::transform_aos_64b::<T, FORWARD>(bytes, n);
            }
            return;
        }
        if width == 1 && TypeId::of::<T>() == TypeId::of::<F4Poly128>() && n >= 16 {
            // SAFETY: `TypeId` guarantees `T` is `F4Poly128`.
            let slice128 = unsafe {
                core::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<F4Poly128>(), n)
            };
            // Parallelize across L2-sized chunks for large 1D vectors (e.g., `2^19`-element spectrum).
            if n >= 32768 {
                const CHUNK: usize = 8192; // 128 KiB per chunk (L2-hot!)
                slice128
                    .par_chunks_exact_mut(CHUNK)
                    .for_each(|chunk| unsafe {
                        avx512_qa::transform_width1_128::<FORWARD>(chunk);
                    });
                // Remaining upper layers (`log2(CHUNK) .. log2(n)`), each chunk is 128 KiB.
                let log_chunk = CHUNK.ilog2() as usize;
                let log_n = n.ilog2() as usize;
                let bytes = F4Poly128::as_bytes_mut(slice128);
                // Convert chunks to SoA in parallel, run upper layers in parallel, convert back.
                bytes
                    .par_chunks_exact_mut(CHUNK * 16)
                    .for_each(|chunk| unsafe {
                        avx512_qa::convert_aos_to_soa_inplace::<F4Poly128>(chunk);
                    });
                let total_chunks = n / CHUNK;
                let chunk_bytes = CHUNK * 16;
                // Run upper layers with sub-stripe parallelism across `CHUNK / 8` 128-byte SoA slots!
                let mut layer = 0;
                let upper_layers = log_n - log_chunk;
                let base_ptr = bytes.as_mut_ptr() as usize;
                while layer < upper_layers {
                    let stride = 1usize << layer;
                    let step = stride << 1;
                    let stride_bytes = stride * chunk_bytes;
                    // Parallelize across all `(blk, j, sub_chunk)` tiles of 8 KiB (64 Soa512s).
                    let pairs = total_chunks / 2;
                    let sub_tiles = chunk_bytes / 8192;
                    (0..pairs * sub_tiles).into_par_iter().for_each(|task| {
                        let pair_idx = task / sub_tiles;
                        let sub = task % sub_tiles;
                        let blk = (pair_idx / stride) * step;
                        let j = pair_idx % stride;
                        let off_start = sub * 8192;
                        let p = (base_ptr + (blk + j) * chunk_bytes + off_start) as *mut u8;
                        let mut off = 0;
                        while off < 8192 {
                            unsafe {
                                let mut x0 = avx512_qa::load_raw_soa512(p.add(off));
                                let mut x1 = avx512_qa::load_raw_soa512(p.add(stride_bytes + off));
                                if FORWARD {
                                    crate::field::simd::avx512_soa::butterfly_t_soa(
                                        &mut x0, &mut x1,
                                    );
                                } else {
                                    crate::field::simd::avx512_soa::butterfly_u_soa(
                                        &mut x0, &mut x1,
                                    );
                                }
                                if layer + 1 == upper_layers {
                                    avx512_qa::store_soa512::<F4Poly128>(p.add(off), x0);
                                    avx512_qa::store_soa512::<F4Poly128>(
                                        p.add(stride_bytes + off),
                                        x1,
                                    );
                                } else {
                                    avx512_qa::store_raw_soa512(p.add(off), x0);
                                    avx512_qa::store_raw_soa512(p.add(stride_bytes + off), x1);
                                }
                            }
                            off += 128;
                        }
                    });
                    layer += 1;
                }
            } else {
                unsafe {
                    avx512_qa::transform_width1_128::<FORWARD>(slice128);
                }
            }
            return;
        }
    }

    transform_scalar::<T, FORWARD>(values, width);
}

/// In-place forward QA CRT transform over `values.len() / width` columns of `width` elements.
pub(crate) fn forward_transform<T: BinaryField>(values: &mut [T], width: usize) {
    transform_dispatch::<T, true>(values, width);
}

/// In-place inverse QA CRT transform over `values.len() / width` columns of `width` elements.
pub(crate) fn inverse_transform<T: BinaryField>(values: &mut [T], width: usize) {
    transform_dispatch::<T, false>(values, width);
}

// ============================================================================
// QA Encoder with Natural-Order L2-Resident Tiled & Row-Blocked Fused Merkle
// ============================================================================

/// Choose internal L2-resident `(tile_cols, num_tiles)` factorization for flat matrices.
/// Purely an internal cache-blocking schedule — output parity and Merkle tree are always in
/// strict natural column order `0, 1, ..., L-1`.
fn choose_flat_tiling(
    cols: usize,
    rows: usize,
    parity_elem_bytes: usize,
) -> Option<(usize, usize)> {
    debug_assert!(cols.is_power_of_two() && rows.is_power_of_two());
    let col_bytes = rows * parity_elem_bytes;
    if rows <= 128 && cols >= 16384 && col_bytes <= 2048 {
        let target_tile_cols = (256 * 1024 / col_bytes).max(16).next_power_of_two();
        let mut tile_cols = target_tile_cols.min(cols / 16);
        while (cols / tile_cols) * col_bytes > 1024 * 1024 && tile_cols * 2 <= cols / 16 {
            tile_cols *= 2;
        }
        let num_tiles = cols / tile_cols;
        if num_tiles >= 16 && tile_cols >= 16 {
            return Some((tile_cols, num_tiles));
        }
    }
    None
}

pub(crate) struct QaEncoder<E, M> {
    log_cols: usize,
    log_inv_rate: usize,
    /// Public spectral multipliers `A_2, ..., A_c` stored natively in `M` (no extra setup tables).
    spectra: Vec<M>,
    _marker: PhantomData<E>,
}

impl<E, M> QaEncoder<E, M>
where
    E: BinaryField,
    M: EmbedInto<E>,
{
    pub(crate) fn new(log_cols: usize, log_inv_rate: usize, spectra: Vec<M>) -> Self {
        let cols = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        assert_eq!(spectra.len(), (inv_rate - 1) * cols);
        Self {
            log_cols,
            log_inv_rate,
            spectra,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn cols(&self) -> usize {
        1usize << self.log_cols
    }

    #[inline]
    pub(crate) fn inv_rate(&self) -> usize {
        1usize << self.log_inv_rate
    }

    #[inline]
    pub(crate) fn spectra(&self) -> &[M] {
        &self.spectra
    }

    /// Encode a single row of length `cols` in `E` into `inv_rate * cols` elements (systematic + parity).
    #[cfg(test)]
    pub(crate) fn encode_row(&self, row: &[E]) -> Vec<E> {
        let cols = self.cols();
        let inv_rate = self.inv_rate();
        assert_eq!(row.len(), cols);
        let mut out = E::zero_vec(inv_rate * cols);
        out[..cols].copy_from_slice(row);

        let mut spec = row.to_vec();
        forward_transform(&mut spec, 1);

        let same_field = TypeId::of::<M>() == TypeId::of::<E>();
        let mut mult_buf = if same_field {
            Vec::new()
        } else {
            E::zero_vec(cols)
        };

        for b in 0..inv_rate - 1 {
            let src_mults = &self.spectra[b * cols..(b + 1) * cols];
            let dst = &mut out[(b + 1) * cols..(b + 2) * cols];
            if same_field {
                // SAFETY: `TypeId` guarantees `M` and `E` are identical types.
                let mults_e: &[E] =
                    unsafe { core::slice::from_raw_parts(src_mults.as_ptr().cast::<E>(), cols) };
                mul_slice_elementwise(&spec, mults_e, dst);
            } else {
                M::embed_slice(src_mults, &mut mult_buf);
                mul_slice_elementwise(&spec, &mult_buf, dst);
            }
            inverse_transform(dst, 1);
        }
        out
    }

    /// Encode witness into natural-order parity blocks AND build the natural-order Merkle tree.
    ///
    /// Returns `(parity, tree)` where `parity` holds ONLY the `(inv_rate - 1) * cols * rows`
    /// parity entries in strict natural column order `K .. cK`, and `tree` commits to leaves
    /// `0, 1, ..., cK - 1` in strict natural column order.
    pub(crate) fn encode_and_commit<W: EmbedInto<E>>(
        &self,
        witness: &[W],
        rows: usize,
    ) -> (AlignedBuf<E>, MerkleTree) {
        let cols = self.cols();
        assert_eq!(witness.len(), cols * rows);

        if let Some((tile_cols, num_tiles)) = choose_flat_tiling(cols, rows, E::NUM_BYTES) {
            self.encode_and_commit_tiled_natural(witness, rows, tile_cols, num_tiles)
        } else {
            self.encode_and_commit_row_blocked(witness, rows)
        }
    }

    /// Natural-order L2-resident 2-factor CRT with fused Merkle hashing!
    ///
    /// Exploits commutativity `E = T_high ⊗ T_low` and `D = U_low ⊗ U_high`:
    /// - Stage 1 (per contiguous natural tile `t`): hash systematic Merkle subtrees + Forward Inner
    ///   CRT (`T_low`) + scatter into striped `work[s][t]`.
    /// - Stage 2 (per contiguous stripe `s`): Forward Outer CRT (`T_high`) + GFNI embed `W->E` +
    ///   multiply by `spectra` + Inverse Outer CRT (`U_high`) + non-temporal scatter directly into
    ///   **natural column order** `parity[b][t * tile_cols + s]`.
    /// - Stage 3 (per contiguous natural parity tile `(b, t)`): Inverse Inner CRT (`U_low`, SoA->AoS)
    ///   fused immediately with natural-order Merkle subtree hashing in L2!
    fn encode_and_commit_tiled_natural<W: EmbedInto<E>>(
        &self,
        witness: &[W],
        rows: usize,
        tile_cols: usize,
        num_tiles: usize,
    ) -> (AlignedBuf<E>, MerkleTree) {
        let cols = self.cols();
        let inv_rate = self.inv_rate();
        let parity_blocks = inv_rate - 1;
        debug_assert_eq!(tile_cols * num_tiles, cols);
        let sys_leaves = cols;
        let total_leaves = inv_rate * cols;

        // Every contiguous natural tile (`tile_cols` leaves) is an exact whole number of Merkle subtrees.
        let subtree_log = DEFAULT_SUBTREE_LOG
            .min(tile_cols.ilog2() as usize)
            .min(sys_leaves.ilog2() as usize);
        let (mut subtrees, subtree_log) = MerkleTree::allocate_arena(total_leaves, subtree_log);
        let subtree_size = 1usize << subtree_log;
        let block_len = 2 * subtree_size;
        let nkey = node_key();
        let sys_key = leaf_key::<W>(rows);
        let par_key = leaf_key::<E>(rows);

        let block_elems = cols * rows;
        let total_parity_elems = parity_blocks * block_elems;
        let use_nt_parity = total_parity_elems * E::NUM_BYTES >= 16 * 1024 * 1024;
        let use_nt_work = block_elems * W::NUM_BYTES >= 16 * 1024 * 1024;
        let mut parity = AlignedBuf::<MaybeUninit<E>>::new_uninit(total_parity_elems);
        let mut work = AlignedBuf::<MaybeUninit<W>>::new_uninit(block_elems);
        // Pre-fault strided scatter targets across disjoint 2 MiB-aligned chunks so multi-threaded
        // Stage 1/2 scatter passes never collide on the same THP/PMD page-fault lock.
        work.prefault_parallel();
        parity.prefault_parallel();

        let tile_elems = tile_cols * rows;
        let tile_digests = 2 * tile_cols;
        let stripe_elems = num_tiles * rows;
        let use_soa_w = can_use_soa512::<W>(rows);
        let use_soa_e = can_use_soa512::<E>(rows);

        // Stage 1: FUSED Systematic Merkle + Forward Inner CRT (`T_low`) + scatter to `work[s][t]`.
        {
            let sys_arena = &mut subtrees[..2 * sys_leaves];
            let work_ptr = work.as_mut_ptr().cast::<W>() as usize;
            let num_threads = rayon_threads().max(1);
            let tile_chunk = (num_tiles / (num_threads * 2)).max(1);
            let sub_elems = subtree_size * rows;
            let block_s1_l2 =
                tile_elems * W::NUM_BYTES > 2 * 1024 * 1024 && tile_cols > subtree_size && use_soa_w;
            sys_arena
                .par_chunks_mut(tile_chunk * tile_digests)
                .zip(witness.par_chunks(tile_chunk * tile_elems))
                .enumerate()
                .for_each(|(task, (arena_group, wit_group))| {
                    let t_base = task * tile_chunk;
                    let mut tile_buf = W::zero_vec(tile_elems);
                    let w_base = work_ptr as *mut W;
                    for (local_t, (arena_slice, src_tile)) in arena_group
                        .chunks_exact_mut(tile_digests)
                        .zip(wit_group.chunks_exact(tile_elems))
                        .enumerate()
                    {
                        let t = t_base + local_t;
                        if block_s1_l2 {
                            for ((sub_block, leaf_chunk), dst_sub) in arena_slice
                                .chunks_exact_mut(block_len)
                                .zip(src_tile.chunks_exact(sub_elems))
                                .zip(tile_buf.chunks_exact_mut(sub_elems))
                            {
                                hash_and_build_subtree(&sys_key, &nkey, leaf_chunk, rows, sub_block);
                                copy_aos_to_soa(leaf_chunk, dst_sub, true);
                                transform_soa_forward_raw(dst_sub, subtree_size, rows, true);
                            }
                            transform_soa_supercols::<W, true>(
                                &mut tile_buf,
                                tile_cols / subtree_size,
                                sub_elems,
                            );
                        } else {
                            // 1a. Build systematic Merkle subtrees while `src_tile` is hot in L2!
                            for (sub_block, leaf_chunk) in arena_slice
                                .chunks_exact_mut(block_len)
                                .zip(src_tile.chunks_exact(sub_elems))
                            {
                                hash_and_build_subtree(&sys_key, &nkey, leaf_chunk, rows, sub_block);
                            }
                            // 1b. Copy `src_tile` (AoS -> SoA) and run Forward Inner CRT (`T_low`).
                            copy_aos_to_soa(src_tile, &mut tile_buf, use_soa_w);
                            transform_soa_forward_raw(&mut tile_buf, tile_cols, rows, use_soa_w);
                        }
                        // 1c. Scatter `tile_buf[s]` into striped `work[s * num_tiles + t]`.
                        unsafe {
                            scatter_tile_to_stripes(
                                &tile_buf,
                                w_base,
                                rows,
                                tile_cols,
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

        // SAFETY: Stage 1 initialized every slot `work[s * num_tiles + t]` for all `s, t`.
        let mut work = unsafe { work.assume_init() };

        // Stage 2: FUSED Forward Outer CRT (`T_high`) + Embed + Scale + Inverse Outer CRT (`U_high`)
        //          + non-temporal scatter directly into NATURAL column order `parity[b][t * tile_cols + s]`!
        {
            let same_w_e = TypeId::of::<W>() == TypeId::of::<E>();
            let parity_ptr = parity.as_mut_ptr().cast::<E>() as usize;
            let spectra = &self.spectra;
            let num_threads = rayon_threads().max(1);
            let stripe_chunk = (tile_cols / (num_threads * 2)).max(1);
            work.par_chunks_mut(stripe_chunk * stripe_elems)
                .enumerate()
                .for_each(|(task, work_group)| {
                    let s_base = task * stripe_chunk;
                    let mut fwd_e_buf = if same_w_e {
                        Vec::new()
                    } else {
                        E::zero_vec(stripe_elems)
                    };
                    let mut out_e = E::zero_vec(stripe_elems);
                    let p_base = parity_ptr as *mut E;
                    for (local_s, stripe_w) in work_group.chunks_exact_mut(stripe_elems).enumerate()
                    {
                        let s = s_base + local_s;
                        // 2a. Forward Outer CRT (`T_high`, SoA -> AoS on final pass).
                        transform_forward_to_aos(stripe_w, num_tiles, rows, use_soa_w);
                        // 2b. Embed `W -> E` (zero-copy when `W == E`).
                        let fwd_e: &[E] = if same_w_e {
                            // SAFETY: `TypeId` guarantees `W` and `E` are identical types.
                            unsafe {
                                core::slice::from_raw_parts(
                                    stripe_w.as_ptr().cast::<E>(),
                                    stripe_elems,
                                )
                            }
                        } else {
                            W::embed_slice(stripe_w, &mut fwd_e_buf);
                            &fwd_e_buf
                        };
                        // 2c. For each parity block: scale -> Inverse Outer CRT (`U_high`) -> scatter natural!
                        for b in 0..parity_blocks {
                            let spec_base = b * cols + s;
                            for t in 0..num_tiles {
                                let m = spectra[spec_base + t * tile_cols].embed();
                                let off = t * rows;
                                E::scale_slice(
                                    &fwd_e[off..off + rows],
                                    &mut out_e[off..off + rows],
                                    m,
                                );
                            }
                            transform_inverse_from_aos(&mut out_e, num_tiles, rows, use_soa_e);
                            let dst_block = unsafe { p_base.add(b * block_elems) };
                            unsafe {
                                scatter_stripe_to_natural(
                                    &out_e,
                                    dst_block,
                                    rows,
                                    tile_cols,
                                    num_tiles,
                                    s,
                                    use_nt_parity,
                                );
                            }
                        }
                    }
                    if use_nt_parity {
                        stream_fence();
                    }
                });
        }
        drop(work);
        // SAFETY: Stage 2 initialized every natural-order slot `parity[b][t * tile_cols + s]` and fenced NT stores.
        let mut parity = unsafe { parity.assume_init() };

        // Stage 3: FUSED Inverse Inner CRT (`U_low`, SoA -> AoS) + NATURAL-ORDER Merkle Subtree Hashing!
        {
            let par_arena = &mut subtrees[2 * sys_leaves..];
            let sub_elems = subtree_size * rows;
            let block_s3_l2 =
                tile_elems * E::NUM_BYTES > 2 * 1024 * 1024 && tile_cols > subtree_size && use_soa_e;
            parity
                .par_chunks_exact_mut(tile_elems)
                .zip(par_arena.par_chunks_exact_mut(tile_digests))
                .for_each(|(tile, arena_slice)| {
                    if block_s3_l2 {
                        transform_soa_supercols::<E, false>(
                            tile,
                            tile_cols / subtree_size,
                            sub_elems,
                        );
                        for (sub_block, leaf_chunk) in arena_slice
                            .chunks_exact_mut(block_len)
                            .zip(tile.chunks_exact_mut(sub_elems))
                        {
                            transform_inverse_to_aos(leaf_chunk, subtree_size, rows, true);
                            hash_and_build_subtree(&par_key, &nkey, leaf_chunk, rows, sub_block);
                        }
                    } else {
                        transform_inverse_to_aos(tile, tile_cols, rows, use_soa_e);
                        for (sub_block, leaf_chunk) in arena_slice
                            .chunks_exact_mut(block_len)
                            .zip(tile.chunks_exact(sub_elems))
                        {
                            hash_and_build_subtree(&par_key, &nkey, leaf_chunk, rows, sub_block);
                        }
                    }
                });
        }

        // SAFETY: Stage 1 and Stage 3 initialized every systematic and parity subtree block.
        let tree = unsafe { MerkleTree::finish_from_subtrees(subtrees, total_leaves, subtree_log) };
        (parity, tree)
    }

    /// Row-blocked natural-order path (tall or small matrices).
    fn encode_and_commit_row_blocked<W: EmbedInto<E>>(
        &self,
        witness: &[W],
        rows: usize,
    ) -> (AlignedBuf<E>, MerkleTree) {
        let cols = self.cols();
        let inv_rate = self.inv_rate();
        let parity_blocks = inv_rate - 1;
        let block_elems = cols * rows;
        let total_parity_elems = parity_blocks * block_elems;
        let use_nt_scatter = total_parity_elems * E::NUM_BYTES >= 16 * 1024 * 1024;
        let mut parity = AlignedBuf::<MaybeUninit<E>>::new_uninit(total_parity_elems);

        // Pick row-strip height `r_blk` so `cols * r_blk * size_of::<E>() <= 512 KiB` and `r_blk * size_of::<E>() >= 128`.
        let min_r = (128 / E::NUM_BYTES).max(1);
        let max_r_l2 = (512 * 1024 / (cols * E::NUM_BYTES).max(1)).max(min_r);
        let use_row_blocking = rows >= 2 * min_r && cols * rows * E::NUM_BYTES > 512 * 1024;

        if use_row_blocking {
            let r_blk = (1usize << max_r_l2.ilog2()).min(rows).max(min_r);
            let num_strips = rows / r_blk;
            let same_field = TypeId::of::<W>() == TypeId::of::<E>();
            let parity_ptr = parity.as_mut_ptr().cast::<E>() as usize;
            let spectra = &self.spectra;
            let use_soa_w = can_use_soa512::<W>(r_blk);
            let use_soa_e = can_use_soa512::<E>(r_blk);

            let num_threads = rayon_threads().max(1);
            let strip_chunk = (num_strips / (num_threads * 2)).max(1);
            let num_tasks = num_strips.div_ceil(strip_chunk);
            (0..num_tasks).into_par_iter().for_each(|task| {
                let s_start = task * strip_chunk;
                let s_end = (s_start + strip_chunk).min(num_strips);
                let strip_elems = cols * r_blk;
                let mut fwd_e = E::zero_vec(strip_elems);
                let mut fwd_w = if same_field {
                    Vec::new()
                } else {
                    W::zero_vec(strip_elems)
                };
                let mut inv_e = if parity_blocks > 1 {
                    E::zero_vec(strip_elems)
                } else {
                    Vec::new()
                };
                let p_base = parity_ptr as *mut E;
                let strip_bytes = r_blk * E::NUM_BYTES;

                for strip in s_start..s_end {
                    let row_off = strip * r_blk;

                    if same_field {
                        let witness_e: &[E] = unsafe {
                            core::slice::from_raw_parts(witness.as_ptr().cast::<E>(), witness.len())
                        };
                        for c in 0..cols {
                            let src = &witness_e[c * rows + row_off..c * rows + row_off + r_blk];
                            fwd_e[c * r_blk..(c + 1) * r_blk].copy_from_slice(src);
                        }
                        if use_soa_e {
                            #[cfg(all(
                                target_arch = "x86_64",
                                target_feature = "avx512f",
                                target_feature = "avx512bw",
                                target_feature = "avx512vl"
                            ))]
                            unsafe {
                                let bytes = E::as_bytes_mut(&mut fwd_e);
                                avx512_qa::convert_aos_to_soa_inplace::<E>(bytes);
                                avx512_qa::transform_soa_to_aos_final::<E, true>(
                                    bytes,
                                    cols,
                                    r_blk * E::NUM_BYTES,
                                );
                            }
                        } else {
                            forward_transform(&mut fwd_e, r_blk);
                        }
                    } else {
                        for c in 0..cols {
                            let src = &witness[c * rows + row_off..c * rows + row_off + r_blk];
                            fwd_w[c * r_blk..(c + 1) * r_blk].copy_from_slice(src);
                        }
                        if use_soa_w {
                            #[cfg(all(
                                target_arch = "x86_64",
                                target_feature = "avx512f",
                                target_feature = "avx512bw",
                                target_feature = "avx512vl"
                            ))]
                            unsafe {
                                let bytes = W::as_bytes_mut(&mut fwd_w);
                                avx512_qa::convert_aos_to_soa_inplace::<W>(bytes);
                                avx512_qa::transform_soa_to_aos_final::<W, true>(
                                    bytes,
                                    cols,
                                    r_blk * W::NUM_BYTES,
                                );
                            }
                        } else {
                            forward_transform(&mut fwd_w, r_blk);
                        }
                        W::embed_slice(&fwd_w, &mut fwd_e);
                    }

                    for b in 0..parity_blocks {
                        let mults = &spectra[b * cols..(b + 1) * cols];
                        let buf: &mut [E] = if b + 1 == parity_blocks {
                            for (c, &m) in mults.iter().enumerate() {
                                E::scale_slice_inplace(
                                    &mut fwd_e[c * r_blk..(c + 1) * r_blk],
                                    m.embed(),
                                );
                            }
                            &mut fwd_e
                        } else {
                            for (c, &m) in mults.iter().enumerate() {
                                E::scale_slice(
                                    &fwd_e[c * r_blk..(c + 1) * r_blk],
                                    &mut inv_e[c * r_blk..(c + 1) * r_blk],
                                    m.embed(),
                                );
                            }
                            &mut inv_e
                        };
                        if use_soa_e {
                            #[cfg(all(
                                target_arch = "x86_64",
                                target_feature = "avx512f",
                                target_feature = "avx512bw",
                                target_feature = "avx512vl"
                            ))]
                            unsafe {
                                let bytes = E::as_bytes_mut(buf);
                                avx512_qa::convert_aos_to_soa_inplace::<E>(bytes);
                                avx512_qa::transform_soa_to_aos_final::<E, false>(
                                    bytes,
                                    cols,
                                    r_blk * E::NUM_BYTES,
                                );
                            }
                        } else {
                            inverse_transform(buf, r_blk);
                        }
                        let block_ptr = unsafe { p_base.add(b * block_elems) };
                        for c in 0..cols {
                            unsafe {
                                let dst = block_ptr.add(c * rows + row_off);
                                if use_nt_scatter {
                                    stream_copy_bytes(
                                        buf.as_ptr().add(c * r_blk).cast::<u8>(),
                                        dst.cast::<u8>(),
                                        strip_bytes,
                                    );
                                } else {
                                    core::ptr::copy_nonoverlapping(
                                        buf.as_ptr().add(c * r_blk),
                                        dst,
                                        r_blk,
                                    );
                                }
                            }
                        }
                    }
                }
                if use_nt_scatter {
                    stream_fence();
                }
            });
        } else {
            let mut fwd_e = E::zero_vec(block_elems);
            if TypeId::of::<W>() == TypeId::of::<E>() {
                let witness_e: &[E] = unsafe {
                    core::slice::from_raw_parts(witness.as_ptr().cast::<E>(), witness.len())
                };
                fwd_e.copy_from_slice(witness_e);
                forward_transform(&mut fwd_e, rows);
            } else {
                let mut fwd_w = witness.to_vec();
                forward_transform(&mut fwd_w, rows);
                W::embed_slice(&fwd_w, &mut fwd_e);
            }
            let mut buf = E::zero_vec(block_elems);
            for b in 0..parity_blocks {
                let mults = &self.spectra[b * cols..(b + 1) * cols];
                for (c, &m) in mults.iter().enumerate() {
                    let off = c * rows;
                    E::scale_slice(
                        &fwd_e[off..off + rows],
                        &mut buf[off..off + rows],
                        m.embed(),
                    );
                }
                inverse_transform(&mut buf, rows);
                write_slice(&mut parity[b * block_elems..(b + 1) * block_elems], &buf);
            }
        }

        // SAFETY: Every parity element was written by either the row-blocked or direct branch above.
        let parity = unsafe { parity.assume_init() };
        let tree = MerkleTree::new_split(witness, &parity, rows);
        (parity, tree)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[allow(clippy::extra_unused_type_parameters)]
#[inline(always)]
fn can_use_soa512<T: BinaryField>(rows: usize) -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    {
        avx512_qa::supports_soa::<T>() && (rows * T::NUM_BYTES).is_multiple_of(128)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    )))]
    {
        let _ = rows;
        false
    }
}

#[inline]
fn rayon_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

#[cfg(test)]
#[inline]
fn mul_slice_elementwise<E: BinaryField>(src: &[E], mult: &[E], dst: &mut [E]) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if TypeId::of::<E>() == TypeId::of::<F4Poly128>() {
        // SAFETY: `TypeId` guarantees `E` is `F4Poly128`.
        unsafe {
            let s = core::slice::from_raw_parts(src.as_ptr().cast::<F4Poly128>(), src.len());
            let m = core::slice::from_raw_parts(mult.as_ptr().cast::<F4Poly128>(), mult.len());
            let d =
                core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<F4Poly128>(), dst.len());
            avx512_qa::mul_slice_128(s, m, d);
        }
        return;
    }
    for ((&s, &m), d) in src.iter().zip(mult).zip(dst) {
        *d = s * m;
    }
}

/// Copy a contiguous tile from AoS `src` into `dst`, converting AoS -> SoA on the fly if `to_soa`.
#[inline]
fn copy_aos_to_soa<T: BinaryField>(src: &[T], dst: &mut [T], to_soa: bool) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if to_soa {
        let src_bytes = T::as_bytes(src);
        let dst_bytes = T::as_bytes_mut(dst);
        debug_assert!(src_bytes.len().is_multiple_of(128));
        let sp = src_bytes.as_ptr();
        let dp = dst_bytes.as_mut_ptr();
        let mut off = 0;
        let len = src_bytes.len();
        unsafe {
            while off < len {
                let v = avx512_qa::load_soa512::<T>(sp.add(off));
                avx512_qa::store_raw_soa512(dp.add(off), v);
                off += 128;
            }
        }
        return;
    }
    let _ = to_soa;
    dst.copy_from_slice(src);
}

#[inline]
fn transform_soa_supercols<T: BinaryField, const FORWARD: bool>(
    buf: &mut [T],
    n_sub: usize,
    sub_elems: usize,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    {
        let bytes = T::as_bytes_mut(buf);
        unsafe {
            avx512_qa::transform_soa_raw::<FORWARD>(bytes, n_sub, sub_elems * T::NUM_BYTES);
        }
        return;
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    )))]
    let _ = (buf, n_sub, sub_elems);
}

#[inline]
fn transform_soa_forward_raw<T: BinaryField>(
    buf: &mut [T],
    n_cols: usize,
    rows: usize,
    is_soa: bool,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if is_soa {
        let bytes = T::as_bytes_mut(buf);
        unsafe {
            avx512_qa::transform_soa_raw::<true>(bytes, n_cols, rows * T::NUM_BYTES);
        }
        return;
    }
    let _ = (n_cols, is_soa);
    forward_transform(buf, rows);
}

#[inline]
fn transform_forward_to_aos<T: BinaryField>(
    buf: &mut [T],
    n_cols: usize,
    rows: usize,
    is_soa: bool,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if is_soa {
        let bytes = T::as_bytes_mut(buf);
        unsafe {
            avx512_qa::transform_soa_to_aos_final::<T, true>(bytes, n_cols, rows * T::NUM_BYTES);
        }
        return;
    }
    let _ = (n_cols, is_soa);
    forward_transform(buf, rows);
}

#[inline]
fn transform_inverse_from_aos<T: BinaryField>(
    buf: &mut [T],
    n_cols: usize,
    rows: usize,
    to_soa: bool,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if to_soa {
        let bytes = T::as_bytes_mut(buf);
        unsafe {
            avx512_qa::convert_aos_to_soa_inplace::<T>(bytes);
            avx512_qa::transform_soa_raw::<false>(bytes, n_cols, rows * T::NUM_BYTES);
        }
        return;
    }
    let _ = (n_cols, to_soa);
    inverse_transform(buf, rows);
}

#[inline]
fn transform_inverse_to_aos<T: BinaryField>(
    buf: &mut [T],
    n_cols: usize,
    rows: usize,
    is_soa: bool,
) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl"
    ))]
    if is_soa {
        let bytes = T::as_bytes_mut(buf);
        unsafe {
            avx512_qa::transform_soa_to_aos_final::<T, false>(bytes, n_cols, rows * T::NUM_BYTES);
        }
        return;
    }
    let _ = (n_cols, is_soa);
    inverse_transform(buf, rows);
}

#[inline]
unsafe fn scatter_tile_to_stripes<T: BinaryField>(
    src: &[T],
    stripes_base: *mut T,
    rows: usize,
    tile_cols: usize,
    num_tiles: usize,
    t: usize,
    non_temporal: bool,
) {
    let stripe_elems = num_tiles * rows;
    let src_ptr = src.as_ptr();
    let col_bytes = rows * T::NUM_BYTES;
    for s in 0..tile_cols {
        unsafe {
            let dst = stripes_base.add(s * stripe_elems + t * rows);
            if non_temporal {
                stream_copy_bytes(
                    src_ptr.add(s * rows).cast::<u8>(),
                    dst.cast::<u8>(),
                    col_bytes,
                );
            } else {
                core::ptr::copy_nonoverlapping(src_ptr.add(s * rows), dst, rows);
            }
        }
    }
}

/// Scatter stripe `s` (`num_tiles` columns) directly into natural column order `t * tile_cols + s`.
#[inline]
unsafe fn scatter_stripe_to_natural<T: BinaryField>(
    src: &[T],
    natural_block_base: *mut T,
    rows: usize,
    tile_cols: usize,
    num_tiles: usize,
    s: usize,
    non_temporal: bool,
) {
    let src_ptr = src.as_ptr();
    let col_bytes = rows * T::NUM_BYTES;
    for t in 0..num_tiles {
        unsafe {
            let dst = natural_block_base.add((t * tile_cols + s) * rows);
            if non_temporal {
                stream_copy_bytes(
                    src_ptr.add(t * rows).cast::<u8>(),
                    dst.cast::<u8>(),
                    col_bytes,
                );
            } else {
                core::ptr::copy_nonoverlapping(src_ptr.add(t * rows), dst, rows);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F4Poly16, F4Poly32, F4Poly64, F4Poly128};
    use rand::{SeedableRng, rngs::StdRng};

    fn check_transform_roundtrip<T: BinaryField>(n_cols: usize, width: usize) {
        let mut rng = StdRng::seed_from_u64(0x1234_5678 ^ ((n_cols as u64) << 16) ^ width as u64);
        let input: Vec<T> = (0..n_cols * width).map(|_| T::random(&mut rng)).collect();

        let mut fast_fwd = input.clone();
        forward_transform(&mut fast_fwd, width);
        let mut ref_fwd = input.clone();
        transform_scalar::<T, true>(&mut ref_fwd, width);
        assert_eq!(fast_fwd, ref_fwd, "forward mismatch n={n_cols} w={width}");

        let mut fast_inv = fast_fwd.clone();
        inverse_transform(&mut fast_inv, width);
        assert_eq!(fast_inv, input, "roundtrip mismatch n={n_cols} w={width}");
    }

    #[test]
    fn transforms_match_scalar_across_all_fields_and_widths() {
        for &(n, w) in &[
            (16, 1),
            (32, 1),
            (64, 1),
            (1024, 1),
            (32768, 1),
            (64, 4),
            (64, 8),
            (64, 16),
            (64, 32),
            (128, 32),
            (256, 64),
        ] {
            check_transform_roundtrip::<F4Poly128>(n, w);
            if n <= 256 {
                check_transform_roundtrip::<F4Poly64>(n, w);
                check_transform_roundtrip::<F4Poly32>(n, w);
                check_transform_roundtrip::<F4Poly16>(n, w);
            }
        }
    }

    fn verify_encoder_against_row_encode<W, E, M>(
        log_cols: usize,
        log_inv_rate: usize,
        rows: usize,
        force_tiling: Option<(usize, usize)>,
    ) where
        W: EmbedInto<E>,
        E: BinaryField,
        M: EmbedInto<E>,
    {
        let mut rng = StdRng::seed_from_u64(9991);
        let cols = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        let spectra: Vec<M> = (0..(inv_rate - 1) * cols)
            .map(|_| M::random(&mut rng))
            .collect();
        let witness: Vec<W> = (0..cols * rows).map(|_| W::random(&mut rng)).collect();

        let encoder = QaEncoder::<E, M>::new(log_cols, log_inv_rate, spectra);
        let (parity, tree) = if let Some((tile_cols, num_tiles)) = force_tiling {
            encoder.encode_and_commit_tiled_natural(&witness, rows, tile_cols, num_tiles)
        } else {
            encoder.encode_and_commit(&witness, rows)
        };

        // Check every row matches `encode_row` in strict natural column order `K .. cK`!
        let mut expected_parity = E::zero_vec((inv_rate - 1) * cols * rows);
        for r in 0..rows {
            let row_e: Vec<E> = (0..cols).map(|c| witness[c * rows + r].embed()).collect();
            let expected = encoder.encode_row(&row_e);
            for (col, &exp) in expected.iter().enumerate().skip(cols) {
                let slot = col - cols;
                expected_parity[slot * rows + r] = exp;
                assert_eq!(
                    parity[slot * rows + r],
                    exp,
                    "parity mismatch at row={r}, col={col}"
                );
            }
        }

        // Verify the Merkle root is BIT-FOR-BIT IDENTICAL to building a fresh natural-order tree!
        let ref_tree = MerkleTree::new_split(&witness, &expected_parity, rows);
        assert_eq!(tree.root(), ref_tree.root());

        // Check Merkle tree opens and verifies properly in natural column order.
        let indices: Vec<usize> = (0..inv_rate * cols).step_by(37).collect();
        let opening = tree.open_split(&witness, &parity, rows, &indices, 2);
        assert!(crate::merkle::verify_split(
            &tree.root(),
            &indices,
            &opening,
            rows,
            cols,
            log_cols + log_inv_rate,
            2,
        ));
    }

    #[test]
    fn encoder_tiled_and_row_blocked_match_naive_natural_order_root() {
        // Small direct path
        verify_encoder_against_row_encode::<F4Poly16, F4Poly64, F4Poly64>(6, 2, 8, None);
        // Tall row-blocking path
        verify_encoder_against_row_encode::<F4Poly32, F4Poly128, F4Poly128>(9, 2, 128, None);
        // Tiled natural-order path (`W == E == F4Poly128`)
        verify_encoder_against_row_encode::<F4Poly128, F4Poly128, F4Poly128>(
            9,
            2,
            32,
            Some((32, 16)),
        );
        // Tiled natural-order path (`W=32, E=128, M=128`)
        verify_encoder_against_row_encode::<F4Poly32, F4Poly128, F4Poly128>(
            9,
            2,
            32,
            Some((32, 16)),
        );
        // Tiled natural-order path (`W=16, E=64, M=64` with 64-byte W columns)
        verify_encoder_against_row_encode::<F4Poly16, F4Poly64, F4Poly64>(9, 2, 32, Some((32, 16)));
        // Tiled natural-order path with `M != E` (`W=128, E=128, M=64`)
        verify_encoder_against_row_encode::<F4Poly128, F4Poly128, F4Poly64>(
            9,
            2,
            32,
            Some((32, 16)),
        );
        // Large-tile (`> 2 MiB`) L2-blocked Stage 1 + Stage 3 path (`tile_cols=4096, rows=64` -> 4 MiB tile)
        verify_encoder_against_row_encode::<F4Poly128, F4Poly128, F4Poly128>(
            13,
            1,
            64,
            Some((4096, 2)),
        );
    }

    #[test]
    fn supercol_radix16_fused_matches_scalar() {
        let mut rng = StdRng::seed_from_u64(0x1616);
        let n_sub = 16usize;
        let sub_elems = 512usize; // 512 * 16 B = 8192 B > 4096 B, triggers fused Radix-16 path
        let total = n_sub * sub_elems;
        let orig: Vec<F4Poly128> = (0..total).map(|_| F4Poly128::random(&mut rng)).collect();

        for forward in [true, false] {
            let mut expected = orig.clone();
            if forward {
                transform_scalar::<F4Poly128, true>(&mut expected, sub_elems);
            } else {
                transform_scalar::<F4Poly128, false>(&mut expected, sub_elems);
            }

            let mut actual = F4Poly128::zero_vec(total);
            let use_soa = can_use_soa512::<F4Poly128>(sub_elems);
            copy_aos_to_soa(&orig, &mut actual, use_soa);
            if use_soa {
                if forward {
                    transform_soa_supercols::<F4Poly128, true>(&mut actual, n_sub, sub_elems);
                } else {
                    transform_soa_supercols::<F4Poly128, false>(&mut actual, n_sub, sub_elems);
                }
                #[cfg(all(
                    target_arch = "x86_64",
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vl"
                ))]
                unsafe {
                    avx512_qa::convert_soa_to_aos_inplace::<F4Poly128>(F4Poly128::as_bytes_mut(
                        &mut actual,
                    ));
                }
            } else if forward {
                forward_transform(&mut actual, sub_elems);
            } else {
                inverse_transform(&mut actual, sub_elems);
            }
            assert_eq!(actual, expected, "supercol Radix-16 mismatch (forward={forward})");
        }
    }
}
