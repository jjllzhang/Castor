//! Algorithm 1 multivariate FFT / IFFT and systematic binary QA code encoder (§4.2).
//!
//! Computes `F = F_2^{\otimes \mu_2}` and `F^{-1} = (F_2^{-1})^{\otimes \mu_2}` where
//! `F_2 = [[1, ω], [1, ω^2]]` and `F_2^{-1} = [[ω^2, ω], [1, 1]]` using conjugate-pair
//! recursion `(a, b)`:
//! - The inner `\mu_2 - 1` layers perform **zero** `F × F_4` multiplications (pure XORs,
//!   4 single-cycle AVX-512 `vpxorq` per 4 columns × 64 bytes).
//! - Only the single top layer performs `k / 2` multiplications by `ω ∈ F_4`.
//! - Systematic rate-`1/c` encoding of an `h × k` matrix (`N = h k`) uses exactly
//!   `(c - 1) N` `F`-multiplications, `(c / 2) N` `F × F_4` multiplications, and
//!   `c N log k` `F`-additions.
//!
//! Exposes both:
//! - `encode_parity`: pure online matrix encoding (no Merkle hashing, for Table 3 microbenchmarks).
//! - `encode_and_commit<H>`: L2-resident 2-factor tiled Algorithm 1 fused with natural-order
//!   domain-separated Merkle tree construction (for `Commit`).

use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{AlignedBuf, stream_copy_bytes, stream_fence, write_slice};
use crate::field::{BinaryField, Poly128};
use crate::hash::{HashSpec, TreeDomain};
use crate::merkle::{DEFAULT_SUBTREE_LOG, MerkleTree, hash_and_build_subtree};

// ============================================================================
// Pure-XOR Cache-Blocked Column Kernels for Algorithm 1
// ============================================================================

/// Zero-cost SIMD/scalar XOR word abstraction (`__m512i`, `u128`, `u8`) so the
/// Algorithm 1 pure-XOR butterfly kernels are written once and compile to `vpxorq`.
trait XorWord: Copy {
    const BYTES: usize;
    unsafe fn load(ptr: *const u8) -> Self;
    unsafe fn store(ptr: *mut u8, val: Self);
    fn xor(self, rhs: Self) -> Self;
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
impl XorWord for core::arch::x86_64::__m512i {
    const BYTES: usize = 64;
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        unsafe { core::arch::x86_64::_mm512_loadu_si512(ptr.cast()) }
    }
    #[inline(always)]
    unsafe fn store(ptr: *mut u8, val: Self) {
        unsafe { core::arch::x86_64::_mm512_storeu_si512(ptr.cast(), val) }
    }
    #[inline(always)]
    fn xor(self, rhs: Self) -> Self {
        unsafe { core::arch::x86_64::_mm512_xor_si512(self, rhs) }
    }
}

impl XorWord for u128 {
    const BYTES: usize = 16;
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        unsafe { ptr.cast::<u128>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store(ptr: *mut u8, val: Self) {
        unsafe { ptr.cast::<u128>().write_unaligned(val) }
    }
    #[inline(always)]
    fn xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

impl XorWord for u8 {
    const BYTES: usize = 1;
    #[inline(always)]
    unsafe fn load(ptr: *const u8) -> Self {
        unsafe { *ptr }
    }
    #[inline(always)]
    unsafe fn store(ptr: *mut u8, val: Self) {
        unsafe { *ptr = val }
    }
    #[inline(always)]
    fn xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

/// Forward quad (`eta = 2`, `q = 1`): `(a0, b0, a1, b1) -> (d0, d0 ^ b0, d1 ^ b1, d1)`.
#[inline(always)]
fn fwd_quad_4<W: XorWord>(x: [W; 4]) -> [W; 4] {
    let d0 = x[0].xor(x[3]);
    let d1 = x[1].xor(x[2]);
    [d0, d0.xor(x[1]), d1.xor(x[3]), d1]
}

/// Inverse quad (`eta = 2`, `q = 1`): `(aL, aR, bL, bR) -> (aL ^ b1, b0, bR ^ b0, b1)`.
#[inline(always)]
fn inv_quad_4<W: XorWord>(y: [W; 4]) -> [W; 4] {
    let b0 = y[0].xor(y[1]);
    let b1 = y[2].xor(y[3]);
    [y[0].xor(b1), b0, y[3].xor(b0), b1]
}

/// Forward mirror pair (`q >= 2`) on `[p0i, p1i, p2i, p3i, p0j, p1j, p2j, p3j]` in place.
#[inline(always)]
fn fwd_mirror_8<W: XorWord>(x: [W; 8]) -> [W; 8] {
    let d0i = x[0].xor(x[3]);
    let d1i = x[1].xor(x[2]);
    let d0j = x[4].xor(x[7]);
    let d1j = x[5].xor(x[6]);
    [
        d0i,
        d0j.xor(x[5]),
        d1i.xor(x[3]),
        d1j,
        d0j,
        d0i.xor(x[1]),
        d1j.xor(x[7]),
        d1i,
    ]
}

/// Inverse mirror pair (`q >= 2`) on `[p0i, p1i, p2i, p3i, p0j, p1j, p2j, p3j]` in place.
#[inline(always)]
fn inv_mirror_8<W: XorWord>(y: [W; 8]) -> [W; 8] {
    let b0i = y[0].xor(y[5]);
    let b1i = y[2].xor(y[7]);
    let b0j = y[4].xor(y[1]);
    let b1j = y[6].xor(y[3]);
    [
        y[0].xor(b1i),
        b0i,
        y[7].xor(b0i),
        b1i,
        y[4].xor(b1j),
        b0j,
        y[3].xor(b0j),
        b1j,
    ]
}

/// 1-layer quad kernel (`eta = 2`) over `count` words of width `W`.
#[inline(always)]
unsafe fn chunks_1layer_quad<W: XorWord, const FWD: bool>(
    mut p0: *mut u8,
    cb: usize,
    cb3: usize,
    count: usize,
) {
    let cb2 = cb << 1;
    for _ in 0..count {
        unsafe {
            let x = [
                W::load(p0),
                W::load(p0.add(cb)),
                W::load(p0.add(cb2)),
                W::load(p0.add(cb3)),
            ];
            let y = if FWD { fwd_quad_4(x) } else { inv_quad_4(x) };
            W::store(p0, y[0]);
            W::store(p0.add(cb), y[1]);
            W::store(p0.add(cb2), y[2]);
            W::store(p0.add(cb3), y[3]);
            p0 = p0.add(W::BYTES);
        }
    }
}

/// 1-layer mirror-pair kernel (`eta >= 3`) over `count` words of width `W`.
#[inline(always)]
unsafe fn chunks_1layer_mirror<W: XorWord, const FWD: bool>(
    mut li: *mut u8,
    mut lj: *mut u8,
    q: usize,
    q3: usize,
    count: usize,
) {
    let q2 = q << 1;
    for _ in 0..count {
        unsafe {
            let x = [
                W::load(li),
                W::load(li.add(q)),
                W::load(li.add(q2)),
                W::load(li.add(q3)),
                W::load(lj),
                W::load(lj.add(q)),
                W::load(lj.add(q2)),
                W::load(lj.add(q3)),
            ];
            let y = if FWD { fwd_mirror_8(x) } else { inv_mirror_8(x) };
            W::store(li, y[0]);
            W::store(li.add(q), y[1]);
            W::store(li.add(q2), y[2]);
            W::store(li.add(q3), y[3]);
            W::store(lj, y[4]);
            W::store(lj.add(q), y[5]);
            W::store(lj.add(q2), y[6]);
            W::store(lj.add(q3), y[7]);
            li = li.add(W::BYTES);
            lj = lj.add(W::BYTES);
        }
    }
}

#[inline]
unsafe fn run_1layer_quad<const FWD: bool>(base: *mut u8, n_cols: usize, col_bytes: usize) {
    let cb3 = 3 * col_bytes;
    let mut blk = 0;
    while blk < n_cols {
        let bp = unsafe { base.add(blk * col_bytes) };
        let mut off = 0usize;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        {
            let count = (col_bytes - off) >> 6;
            if count > 0 {
                unsafe {
                    chunks_1layer_quad::<core::arch::x86_64::__m512i, FWD>(
                        bp.add(off),
                        col_bytes,
                        cb3,
                        count,
                    );
                }
                off += count << 6;
            }
        }
        let count16 = (col_bytes - off) >> 4;
        if count16 > 0 {
            unsafe {
                chunks_1layer_quad::<u128, FWD>(bp.add(off), col_bytes, cb3, count16);
            }
            off += count16 << 4;
        }
        if off < col_bytes {
            unsafe {
                chunks_1layer_quad::<u8, FWD>(bp.add(off), col_bytes, cb3, col_bytes - off);
            }
        }
        blk += 4;
    }
}

#[inline]
unsafe fn run_1layer_mirror<const FWD: bool>(
    base: *mut u8,
    n_cols: usize,
    col_bytes: usize,
    eta: usize,
) {
    let blk_len = 1usize << eta;
    let q = blk_len >> 2;
    let half_q = q >> 1;
    let q_bytes = q * col_bytes;
    let q3_bytes = 3 * q_bytes;
    let mut blk = 0;
    while blk < n_cols {
        let bp = unsafe { base.add(blk * col_bytes) };
        for i in 0..half_q {
            let j = q - 1 - i;
            let li = unsafe { bp.add(i * col_bytes) };
            let lj = unsafe { bp.add(j * col_bytes) };
            let mut off = 0usize;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
            {
                let count = (col_bytes - off) >> 6;
                if count > 0 {
                    unsafe {
                        chunks_1layer_mirror::<core::arch::x86_64::__m512i, FWD>(
                            li.add(off),
                            lj.add(off),
                            q_bytes,
                            q3_bytes,
                            count,
                        );
                    }
                    off += count << 6;
                }
            }
            let count16 = (col_bytes - off) >> 4;
            if count16 > 0 {
                unsafe {
                    chunks_1layer_mirror::<u128, FWD>(
                        li.add(off),
                        lj.add(off),
                        q_bytes,
                        q3_bytes,
                        count16,
                    );
                }
                off += count16 << 4;
            }
            if off < col_bytes {
                unsafe {
                    chunks_1layer_mirror::<u8, FWD>(
                        li.add(off),
                        lj.add(off),
                        q_bytes,
                        q3_bytes,
                        col_bytes - off,
                    );
                }
            }
        }
        blk += blk_len;
    }
}

#[inline]
unsafe fn run_layer_range<const FWD: bool>(
    base: *mut u8,
    n_cols: usize,
    col_bytes: usize,
    low_eta: usize,
    high_eta: usize,
) {
    if FWD {
        for eta in low_eta..=high_eta {
            if eta == 2 {
                unsafe { run_1layer_quad::<true>(base, n_cols, col_bytes); }
            } else {
                unsafe { run_1layer_mirror::<true>(base, n_cols, col_bytes, eta); }
            }
        }
    } else {
        for eta in (low_eta..=high_eta).rev() {
            if eta == 2 {
                unsafe { run_1layer_quad::<false>(base, n_cols, col_bytes); }
            } else {
                unsafe { run_1layer_mirror::<false>(base, n_cols, col_bytes, eta); }
            }
        }
    }
}

/// Run Algorithm 1 forward pure-XOR inner layers `start_eta ..= end_eta` in place on
/// `n_cols` columns, each `col_bytes` bytes wide. Performs **zero** `mul_omega`, using simple
/// single-level cache blocking (`<= 256 KiB`) for inner layers.
pub(crate) fn alg1_fwd_inner_bytes(
    buf: &mut [u8],
    n_cols: usize,
    col_bytes: usize,
    start_eta: usize,
    end_eta: usize,
) {
    debug_assert!(n_cols.is_power_of_two());
    debug_assert_eq!(buf.len(), n_cols * col_bytes);
    if start_eta > end_eta {
        return;
    }
    debug_assert!(start_eta >= 2 && (1usize << end_eta) <= n_cols);
    let base = buf.as_mut_ptr();
    let cache_cols = (256 * 1024 / col_bytes.max(1)).max(4);
    let split_eta = end_eta.min(cache_cols.ilog2() as usize);
    if split_eta >= start_eta {
        let sub_cols = (1usize << split_eta).min(n_cols);
        let mut blk = 0;
        while blk < n_cols {
            unsafe {
                run_layer_range::<true>(base.add(blk * col_bytes), sub_cols, col_bytes, start_eta, split_eta);
            }
            blk += sub_cols;
        }
    }
    if split_eta < end_eta {
        let outer_start = (split_eta + 1).max(start_eta);
        unsafe {
            run_layer_range::<true>(base, n_cols, col_bytes, outer_start, end_eta);
        }
    }
}

/// Run Algorithm 1 inverse pure-XOR inner layers `start_eta` down to `end_eta` in place on
/// `n_cols` columns, each `col_bytes` bytes wide. Performs **zero** `mul_omega`, using simple
/// single-level cache blocking (`<= 256 KiB`) for inner layers.
pub(crate) fn alg1_inv_inner_bytes(
    buf: &mut [u8],
    n_cols: usize,
    col_bytes: usize,
    start_eta: usize,
    end_eta: usize,
) {
    debug_assert!(n_cols.is_power_of_two());
    debug_assert_eq!(buf.len(), n_cols * col_bytes);
    if start_eta < end_eta {
        return;
    }
    debug_assert!(end_eta >= 2 && (1usize << start_eta) <= n_cols);
    let base = buf.as_mut_ptr();
    let cache_cols = (256 * 1024 / col_bytes.max(1)).max(4);
    let split_eta = start_eta.min(cache_cols.ilog2() as usize);
    if split_eta < start_eta {
        let outer_low = (split_eta + 1).max(end_eta);
        unsafe {
            run_layer_range::<false>(base, n_cols, col_bytes, outer_low, start_eta);
        }
    }
    if split_eta >= end_eta {
        let sub_cols = (1usize << split_eta).min(n_cols);
        let mut blk = 0;
        while blk < n_cols {
            unsafe {
                run_layer_range::<false>(base.add(blk * col_bytes), sub_cols, col_bytes, end_eta, split_eta);
            }
            blk += sub_cols;
        }
    }
}

/// Algorithm 1 forward top layer on `n_cols` columns of `width` `Poly128` elements:
/// `(a, b) -> (a + ω·b, rev(a + ω^2·b))`. Performs exactly `(n_cols / 2) * width` `mul_omega`.
pub(crate) fn alg1_fwd_top(values: &mut [Poly128], width: usize) {
    let n_cols = values.len() / width;
    debug_assert!(n_cols.is_power_of_two() && n_cols >= 2);
    let half = n_cols >> 1;
    let ptr = values.as_mut_ptr();

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if width >= 4 {
        use crate::field::poly128::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::_mm512_xor_si512;
        unsafe {
            let w_vec = broadcast_128x4(Poly128::OMEGA);
            let w_sum = prep_sum_128x4(w_vec);
            if half == 1 {
                let mut off = 0;
                while off + 4 <= width {
                    let a = load_128x4(ptr.add(off));
                    let b = load_128x4(ptr.add(width + off));
                    let v0 = _mm512_xor_si512(a, mul_128x4_prepped(b, w_vec, w_sum));
                    let v1 = _mm512_xor_si512(v0, b);
                    store_128x4(ptr.add(off), v0);
                    store_128x4(ptr.add(width + off), v1);
                    off += 4;
                }
                while off < width {
                    let a = *ptr.add(off);
                    let b = *ptr.add(width + off);
                    let v0 = a + b.mul_omega();
                    *ptr.add(off) = v0;
                    *ptr.add(width + off) = v0 + b;
                    off += 1;
                }
                return;
            }
            for i in 0..(half >> 1) {
                let j = half - 1 - i;
                let pa_i = ptr.add(i * width);
                let pb_i = ptr.add((half + i) * width);
                let pa_j = ptr.add(j * width);
                let pb_j = ptr.add((half + j) * width);
                let mut off = 0;
                while off + 4 <= width {
                    let ai = load_128x4(pa_i.add(off));
                    let bi = load_128x4(pb_i.add(off));
                    let aj = load_128x4(pa_j.add(off));
                    let bj = load_128x4(pb_j.add(off));
                    let v0i = _mm512_xor_si512(ai, mul_128x4_prepped(bi, w_vec, w_sum));
                    let v0j = _mm512_xor_si512(aj, mul_128x4_prepped(bj, w_vec, w_sum));
                    store_128x4(pa_i.add(off), v0i);
                    store_128x4(pb_j.add(off), _mm512_xor_si512(v0i, bi));
                    store_128x4(pa_j.add(off), v0j);
                    store_128x4(pb_i.add(off), _mm512_xor_si512(v0j, bj));
                    off += 4;
                }
                while off < width {
                    let ai = *pa_i.add(off);
                    let bi = *pb_i.add(off);
                    let aj = *pa_j.add(off);
                    let bj = *pb_j.add(off);
                    let v0i = ai + bi.mul_omega();
                    let v0j = aj + bj.mul_omega();
                    *pa_i.add(off) = v0i;
                    *pb_j.add(off) = v0i + bi;
                    *pa_j.add(off) = v0j;
                    *pb_i.add(off) = v0j + bj;
                    off += 1;
                }
            }
        }
        return;
    }

    if half == 1 {
        let (a_col, b_col) = values.split_at_mut(width);
        for (a, b) in a_col.iter_mut().zip(b_col) {
            let v0 = *a + b.mul_omega();
            *a = v0;
            *b = v0 + *b;
        }
        return;
    }
    for i in 0..(half >> 1) {
        let j = half - 1 - i;
        unsafe {
            let pa_i = ptr.add(i * width);
            let pb_i = ptr.add((half + i) * width);
            let pa_j = ptr.add(j * width);
            let pb_j = ptr.add((half + j) * width);
            for off in 0..width {
                let ai = *pa_i.add(off);
                let bi = *pb_i.add(off);
                let aj = *pa_j.add(off);
                let bj = *pb_j.add(off);
                let v0i = ai + bi.mul_omega();
                let v0j = aj + bj.mul_omega();
                *pa_i.add(off) = v0i;
                *pb_j.add(off) = v0i + bi;
                *pa_j.add(off) = v0j;
                *pb_i.add(off) = v0j + bj;
            }
        }
    }
}

/// Algorithm 1 inverse top layer on `n_cols` columns of `width` `Poly128` elements:
/// `(v0, v1) -> (v0 + ω·(v0 + rev(v1)), v0 + rev(v1))`. Performs exactly `(n_cols / 2) * width` `mul_omega`.
pub(crate) fn alg1_inv_top(values: &mut [Poly128], width: usize) {
    let n_cols = values.len() / width;
    debug_assert!(n_cols.is_power_of_two() && n_cols >= 2);
    let half = n_cols >> 1;
    let ptr = values.as_mut_ptr();

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if width >= 4 {
        use crate::field::poly128::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::_mm512_xor_si512;
        unsafe {
            let w_vec = broadcast_128x4(Poly128::OMEGA);
            let w_sum = prep_sum_128x4(w_vec);
            if half == 1 {
                let mut off = 0;
                while off + 4 <= width {
                    let v0 = load_128x4(ptr.add(off));
                    let v1 = load_128x4(ptr.add(width + off));
                    let b = _mm512_xor_si512(v0, v1);
                    let a = _mm512_xor_si512(v0, mul_128x4_prepped(b, w_vec, w_sum));
                    store_128x4(ptr.add(off), a);
                    store_128x4(ptr.add(width + off), b);
                    off += 4;
                }
                while off < width {
                    let v0 = *ptr.add(off);
                    let v1 = *ptr.add(width + off);
                    let b = v0 + v1;
                    *ptr.add(off) = v0 + b.mul_omega();
                    *ptr.add(width + off) = b;
                    off += 1;
                }
                return;
            }
            for i in 0..(half >> 1) {
                let j = half - 1 - i;
                let p0_i = ptr.add(i * width);
                let p1_i = ptr.add((half + i) * width);
                let p0_j = ptr.add(j * width);
                let p1_j = ptr.add((half + j) * width);
                let mut off = 0;
                while off + 4 <= width {
                    let v0i = load_128x4(p0_i.add(off));
                    let v1j = load_128x4(p1_j.add(off));
                    let v0j = load_128x4(p0_j.add(off));
                    let v1i = load_128x4(p1_i.add(off));
                    let bi = _mm512_xor_si512(v0i, v1j);
                    let ai = _mm512_xor_si512(v0i, mul_128x4_prepped(bi, w_vec, w_sum));
                    let bj = _mm512_xor_si512(v0j, v1i);
                    let aj = _mm512_xor_si512(v0j, mul_128x4_prepped(bj, w_vec, w_sum));
                    store_128x4(p0_i.add(off), ai);
                    store_128x4(p1_i.add(off), bi);
                    store_128x4(p0_j.add(off), aj);
                    store_128x4(p1_j.add(off), bj);
                    off += 4;
                }
                while off < width {
                    let v0i = *p0_i.add(off);
                    let v1j = *p1_j.add(off);
                    let v0j = *p0_j.add(off);
                    let v1i = *p1_i.add(off);
                    let bi = v0i + v1j;
                    let ai = v0i + bi.mul_omega();
                    let bj = v0j + v1i;
                    let aj = v0j + bj.mul_omega();
                    *p0_i.add(off) = ai;
                    *p1_i.add(off) = bi;
                    *p0_j.add(off) = aj;
                    *p1_j.add(off) = bj;
                    off += 1;
                }
            }
        }
        return;
    }

    if half == 1 {
        let (v0_col, v1_col) = values.split_at_mut(width);
        for (v0, v1) in v0_col.iter_mut().zip(v1_col) {
            let b = *v0 + *v1;
            *v0 += b.mul_omega();
            *v1 = b;
        }
        return;
    }
    for i in 0..(half >> 1) {
        let j = half - 1 - i;
        unsafe {
            let p0_i = ptr.add(i * width);
            let p1_i = ptr.add((half + i) * width);
            let p0_j = ptr.add(j * width);
            let p1_j = ptr.add((half + j) * width);
            for off in 0..width {
                let v0i = *p0_i.add(off);
                let v1j = *p1_j.add(off);
                let v0j = *p0_j.add(off);
                let v1i = *p1_i.add(off);
                let bi = v0i + v1j;
                let ai = v0i + bi.mul_omega();
                let bj = v0j + v1i;
                let aj = v0j + bj.mul_omega();
                *p0_i.add(off) = ai;
                *p1_i.add(off) = bi;
                *p0_j.add(off) = aj;
                *p1_j.add(off) = bj;
            }
        }
    }
}

/// Fast vectorized & parallel 1D (`width == 1`) Algorithm 1 forward transform on `Poly128` (`n >= 16`).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
unsafe fn alg1_fwd_width1_poly128(values: &mut [Poly128]) {
    use crate::field::poly128::avx512::{
        broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
    };
    use core::arch::x86_64::*;

    #[inline]
    unsafe fn fwd_layer_range(
        p0: *mut Poly128,
        p1: *mut Poly128,
        p2: *mut Poly128,
        p3: *mut Poly128,
        q: usize,
        i_start: usize,
        i_end: usize,
    ) {
        unsafe {
            let rev4 = _mm512_set_epi64(1, 0, 3, 2, 5, 4, 7, 6);
            let mut i = i_start;
            while i < i_end {
                let j_start = q - i - 4;
                let a0i = load_128x4(p0.add(i));
                let b0i = load_128x4(p1.add(i));
                let a1i = load_128x4(p2.add(i));
                let b1i = load_128x4(p3.add(i));

                let a0j = _mm512_permutexvar_epi64(rev4, load_128x4(p0.add(j_start)));
                let b0j = _mm512_permutexvar_epi64(rev4, load_128x4(p1.add(j_start)));
                let a1j = _mm512_permutexvar_epi64(rev4, load_128x4(p2.add(j_start)));
                let b1j = _mm512_permutexvar_epi64(rev4, load_128x4(p3.add(j_start)));

                let d0i = _mm512_xor_si512(a0i, b1i);
                let d1i = _mm512_xor_si512(b0i, a1i);
                let d0j = _mm512_xor_si512(a0j, b1j);
                let d1j = _mm512_xor_si512(b0j, a1j);

                store_128x4(p0.add(i), d0i);
                store_128x4(
                    p1.add(j_start),
                    _mm512_permutexvar_epi64(rev4, _mm512_xor_si512(d0i, b0i)),
                );
                store_128x4(p2.add(i), _mm512_xor_si512(d1i, b1i));
                store_128x4(p3.add(j_start), _mm512_permutexvar_epi64(rev4, d1i));

                store_128x4(p0.add(j_start), _mm512_permutexvar_epi64(rev4, d0j));
                store_128x4(p1.add(i), _mm512_xor_si512(d0j, b0j));
                store_128x4(
                    p2.add(j_start),
                    _mm512_permutexvar_epi64(rev4, _mm512_xor_si512(d1j, b1j)),
                );
                store_128x4(p3.add(i), d1j);
                i += 4;
            }
        }
    }

    #[inline]
    unsafe fn fwd_top_range(p0: *mut Poly128, p1: *mut Poly128, half: usize, i_start: usize, i_end: usize) {
        unsafe {
            let rev4 = _mm512_set_epi64(1, 0, 3, 2, 5, 4, 7, 6);
            let w_vec = broadcast_128x4(Poly128::OMEGA);
            let w_sum = prep_sum_128x4(w_vec);
            let mut i = i_start;
            while i < i_end {
                let j_start = half - i - 4;
                let ai = load_128x4(p0.add(i));
                let bi = load_128x4(p1.add(i));
                let aj = _mm512_permutexvar_epi64(rev4, load_128x4(p0.add(j_start)));
                let bj = _mm512_permutexvar_epi64(rev4, load_128x4(p1.add(j_start)));
                let v0i = _mm512_xor_si512(ai, mul_128x4_prepped(bi, w_vec, w_sum));
                let v0j = _mm512_xor_si512(aj, mul_128x4_prepped(bj, w_vec, w_sum));
                store_128x4(p0.add(i), v0i);
                store_128x4(
                    p1.add(j_start),
                    _mm512_permutexvar_epi64(rev4, _mm512_xor_si512(v0i, bi)),
                );
                store_128x4(p0.add(j_start), _mm512_permutexvar_epi64(rev4, v0j));
                store_128x4(p1.add(i), _mm512_xor_si512(v0j, bj));
                i += 4;
            }
        }
    }

    let n = values.len();
    let log_n = n.ilog2() as usize;

    // L2-resident tile pass for `eta = 2..=tile_log` (`8192` elems = `128 KiB`).
    let tile_log = log_n.min(13);
    let tile_len = 1usize << tile_log;
    let run_tile = |tile: &mut [Poly128]| {
        let small_end = tile_log.min(4);
        alg1_fwd_inner_bytes(Poly128::as_bytes_mut(tile), tile_len, 16, 2, small_end);
        let tbase = tile.as_mut_ptr();
        for eta in 5..=tile_log {
            let blk_len = 1usize << eta;
            let q = blk_len >> 2;
            let half_q = q >> 1;
            let mut blk = 0;
            while blk < tile_len {
                unsafe {
                    fwd_layer_range(
                        tbase.add(blk),
                        tbase.add(blk + q),
                        tbase.add(blk + 2 * q),
                        tbase.add(blk + 3 * q),
                        q,
                        0,
                        half_q,
                    );
                }
                blk += blk_len;
            }
        }
    };
    if n >= 65536 {
        values.par_chunks_exact_mut(tile_len).for_each(run_tile);
    } else {
        values.chunks_exact_mut(tile_len).for_each(run_tile);
    }

    // Upper layers `eta > tile_log` parallelized across blocks and/or within large blocks.
    let num_threads = rayon_threads().max(1);
    let base_addr = values.as_mut_ptr() as usize;
    for eta in (tile_log + 1)..=log_n {
        let blk_len = 1usize << eta;
        let q = blk_len >> 2;
        let half_q = q >> 1;
        let num_blks = n / blk_len;
        if num_blks >= num_threads {
            (0..num_blks).into_par_iter().for_each(|b_idx| {
                let p = (base_addr as *mut Poly128).wrapping_add(b_idx * blk_len);
                unsafe {
                    fwd_layer_range(p, p.add(q), p.add(2 * q), p.add(3 * q), q, 0, half_q);
                }
            });
        } else {
            let chunk = ((half_q / num_threads).max(256) + 3) & !3;
            let tasks_per_blk = half_q.div_ceil(chunk);
            (0..num_blks * tasks_per_blk)
                .into_par_iter()
                .for_each(|tid| {
                    let b_idx = tid / tasks_per_blk;
                    let c_idx = tid % tasks_per_blk;
                    let i_start = c_idx * chunk;
                    let i_end = (i_start + chunk).min(half_q);
                    let p = (base_addr as *mut Poly128).wrapping_add(b_idx * blk_len);
                    unsafe {
                        fwd_layer_range(p, p.add(q), p.add(2 * q), p.add(3 * q), q, i_start, i_end);
                    }
                });
        }
    }

    // Top layer (`n/2` mul_omega, 4-wide VPCLMULQDQ, parallelized for large `n`).
    let half = n >> 1;
    let half_half = half >> 1;
    if n >= 65536 {
        let chunk = ((half_half / num_threads).max(256) + 3) & !3;
        let num_tasks = half_half.div_ceil(chunk);
        (0..num_tasks).into_par_iter().for_each(|tid| {
            let i_start = tid * chunk;
            let i_end = (i_start + chunk).min(half_half);
            let p0 = base_addr as *mut Poly128;
            let p1 = p0.wrapping_add(half);
            unsafe {
                fwd_top_range(p0, p1, half, i_start, i_end);
            }
        });
    } else {
        let p0 = values.as_mut_ptr();
        unsafe {
            fwd_top_range(p0, p0.add(half), half, 0, half_half);
        }
    }
}

/// Fast vectorized & parallel 1D (`width == 1`) Algorithm 1 inverse transform on `Poly128` (`n >= 16`).
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
unsafe fn alg1_inv_width1_poly128(values: &mut [Poly128]) {
    use crate::field::poly128::avx512::{
        broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
    };
    use core::arch::x86_64::*;

    #[inline]
    unsafe fn inv_top_range(p0: *mut Poly128, p1: *mut Poly128, half: usize, i_start: usize, i_end: usize) {
        unsafe {
            let rev4 = _mm512_set_epi64(1, 0, 3, 2, 5, 4, 7, 6);
            let w_vec = broadcast_128x4(Poly128::OMEGA);
            let w_sum = prep_sum_128x4(w_vec);
            let mut i = i_start;
            while i < i_end {
                let j_start = half - i - 4;
                let v0i = load_128x4(p0.add(i));
                let v1j = _mm512_permutexvar_epi64(rev4, load_128x4(p1.add(j_start)));
                let v0j = _mm512_permutexvar_epi64(rev4, load_128x4(p0.add(j_start)));
                let v1i = load_128x4(p1.add(i));
                let bi = _mm512_xor_si512(v0i, v1j);
                let ai = _mm512_xor_si512(v0i, mul_128x4_prepped(bi, w_vec, w_sum));
                let bj = _mm512_xor_si512(v0j, v1i);
                let aj = _mm512_xor_si512(v0j, mul_128x4_prepped(bj, w_vec, w_sum));
                store_128x4(p0.add(i), ai);
                store_128x4(p1.add(i), bi);
                store_128x4(p0.add(j_start), _mm512_permutexvar_epi64(rev4, aj));
                store_128x4(p1.add(j_start), _mm512_permutexvar_epi64(rev4, bj));
                i += 4;
            }
        }
    }

    #[inline]
    unsafe fn inv_layer_range(
        p0: *mut Poly128,
        p1: *mut Poly128,
        p2: *mut Poly128,
        p3: *mut Poly128,
        q: usize,
        i_start: usize,
        i_end: usize,
    ) {
        unsafe {
            let rev4 = _mm512_set_epi64(1, 0, 3, 2, 5, 4, 7, 6);
            let mut i = i_start;
            while i < i_end {
                let j_start = q - i - 4;
                let ali = load_128x4(p0.add(i));
                let arj = _mm512_permutexvar_epi64(rev4, load_128x4(p1.add(j_start)));
                let bli = load_128x4(p2.add(i));
                let brj = _mm512_permutexvar_epi64(rev4, load_128x4(p3.add(j_start)));

                let alj = _mm512_permutexvar_epi64(rev4, load_128x4(p0.add(j_start)));
                let ari = load_128x4(p1.add(i));
                let blj = _mm512_permutexvar_epi64(rev4, load_128x4(p2.add(j_start)));
                let bri = load_128x4(p3.add(i));

                let b0i = _mm512_xor_si512(ali, arj);
                let b1i = _mm512_xor_si512(bli, brj);
                let b0j = _mm512_xor_si512(alj, ari);
                let b1j = _mm512_xor_si512(blj, bri);

                store_128x4(p0.add(i), _mm512_xor_si512(ali, b1i));
                store_128x4(p1.add(i), b0i);
                store_128x4(p2.add(i), _mm512_xor_si512(brj, b0i));
                store_128x4(p3.add(i), b1i);

                store_128x4(
                    p0.add(j_start),
                    _mm512_permutexvar_epi64(rev4, _mm512_xor_si512(alj, b1j)),
                );
                store_128x4(p1.add(j_start), _mm512_permutexvar_epi64(rev4, b0j));
                store_128x4(
                    p2.add(j_start),
                    _mm512_permutexvar_epi64(rev4, _mm512_xor_si512(bri, b0j)),
                );
                store_128x4(p3.add(j_start), _mm512_permutexvar_epi64(rev4, b1j));
                i += 4;
            }
        }
    }

    let n = values.len();
    let log_n = n.ilog2() as usize;
    let num_threads = rayon_threads().max(1);
    let base_addr = values.as_mut_ptr() as usize;
    let half = n >> 1;
    let half_half = half >> 1;

    if n >= 65536 {
        let chunk = ((half_half / num_threads).max(256) + 3) & !3;
        let num_tasks = half_half.div_ceil(chunk);
        (0..num_tasks).into_par_iter().for_each(|tid| {
            let i_start = tid * chunk;
            let i_end = (i_start + chunk).min(half_half);
            let p0 = base_addr as *mut Poly128;
            let p1 = p0.wrapping_add(half);
            unsafe {
                inv_top_range(p0, p1, half, i_start, i_end);
            }
        });
    } else {
        let p0 = values.as_mut_ptr();
        unsafe {
            inv_top_range(p0, p0.add(half), half, 0, half_half);
        }
    }

    let tile_log = log_n.min(13);
    let tile_len = 1usize << tile_log;
    for eta in ((tile_log + 1)..=log_n).rev() {
        let blk_len = 1usize << eta;
        let q = blk_len >> 2;
        let half_q = q >> 1;
        let num_blks = n / blk_len;
        if num_blks >= num_threads {
            (0..num_blks).into_par_iter().for_each(|b_idx| {
                let p = (base_addr as *mut Poly128).wrapping_add(b_idx * blk_len);
                unsafe {
                    inv_layer_range(p, p.add(q), p.add(2 * q), p.add(3 * q), q, 0, half_q);
                }
            });
        } else {
            let chunk = ((half_q / num_threads).max(256) + 3) & !3;
            let tasks_per_blk = half_q.div_ceil(chunk);
            (0..num_blks * tasks_per_blk)
                .into_par_iter()
                .for_each(|tid| {
                    let b_idx = tid / tasks_per_blk;
                    let c_idx = tid % tasks_per_blk;
                    let i_start = c_idx * chunk;
                    let i_end = (i_start + chunk).min(half_q);
                    let p = (base_addr as *mut Poly128).wrapping_add(b_idx * blk_len);
                    unsafe {
                        inv_layer_range(p, p.add(q), p.add(2 * q), p.add(3 * q), q, i_start, i_end);
                    }
                });
        }
    }

    let run_tile = |tile: &mut [Poly128]| {
        let tbase = tile.as_mut_ptr();
        for eta in (5..=tile_log).rev() {
            let blk_len = 1usize << eta;
            let q = blk_len >> 2;
            let half_q = q >> 1;
            let mut blk = 0;
            while blk < tile_len {
                unsafe {
                    inv_layer_range(
                        tbase.add(blk),
                        tbase.add(blk + q),
                        tbase.add(blk + 2 * q),
                        tbase.add(blk + 3 * q),
                        q,
                        0,
                        half_q,
                    );
                }
                blk += blk_len;
            }
        }
        let small_end = tile_log.min(4);
        alg1_inv_inner_bytes(Poly128::as_bytes_mut(tile), tile_len, 16, small_end, 2);
    };
    if n >= 65536 {
        values.par_chunks_exact_mut(tile_len).for_each(run_tile);
    } else {
        values.chunks_exact_mut(tile_len).for_each(run_tile);
    }
}

/// In-place Algorithm 1 forward multivariate FFT `F = F_2^{\otimes \mu_2}` over
/// `values.len() / width` columns of `width` `Poly128` elements.
///
/// Uses `k log k` field additions and exactly `k / 2` `F × F_4` multiplications per row.
pub fn forward_transform(values: &mut [Poly128], width: usize) {
    assert!(width > 0 && values.len().is_multiple_of(width));
    let n_cols = values.len() / width;
    assert!(n_cols.is_power_of_two());
    if n_cols <= 1 {
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if width == 1 && n_cols >= 16 {
        unsafe {
            alg1_fwd_width1_poly128(values);
        }
        return;
    }

    let log_n = n_cols.ilog2() as usize;
    if log_n >= 2 {
        alg1_fwd_inner_bytes(
            Poly128::as_bytes_mut(values),
            n_cols,
            width * Poly128::NUM_BYTES,
            2,
            log_n,
        );
    }
    alg1_fwd_top(values, width);
}

/// In-place Algorithm 1 inverse multivariate IFFT `F^{-1} = (F_2^{-1})^{\otimes \mu_2}` over
/// `values.len() / width` columns of `width` `Poly128` elements.
///
/// Uses `k log k` field additions and exactly `k / 2` `F × F_4` multiplications per row.
pub fn inverse_transform(values: &mut [Poly128], width: usize) {
    assert!(width > 0 && values.len().is_multiple_of(width));
    let n_cols = values.len() / width;
    assert!(n_cols.is_power_of_two());
    if n_cols <= 1 {
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if width == 1 && n_cols >= 16 {
        unsafe {
            alg1_inv_width1_poly128(values);
        }
        return;
    }

    let log_n = n_cols.ilog2() as usize;
    alg1_inv_top(values, width);
    if log_n >= 2 {
        alg1_inv_inner_bytes(
            Poly128::as_bytes_mut(values),
            n_cols,
            width * Poly128::NUM_BYTES,
            log_n,
            2,
        );
    }
}

/// In-place transpose inverse transform `(F^{-1})^T w = rev(FFT(rev(w)))` (§4.2).
pub fn transpose_inverse_transform(values: &mut [Poly128]) {
    if values.len() <= 1 {
        return;
    }
    values.reverse();
    forward_transform(values, 1);
    values.reverse();
}

// ============================================================================
// QA Systematic Matrix Encoder (2-Factor Tiled Algorithm 1 + Optional Fused Merkle)
// ============================================================================

/// Choose internal cache-friendly `(tile_cols, num_tiles)` factorization for 2-factor tiled Algorithm 1.
fn choose_alg1_tiling(cols: usize, rows: usize, elem_bytes: usize) -> Option<(usize, usize)> {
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

/// Process a single mirror stripe `(s, sp)` in Stage 2: forward upper Algorithm 1, top `mul_omega`,
/// pointwise spectral multiply, inverse top `mul_omega`, inverse upper Algorithm 1, and scatter.
///
/// Scales the final parity block (the only block when `c = 2`) in place to avoid an extra copy.
#[allow(clippy::too_many_arguments)]
unsafe fn process_stage2_mirror_stripe(
    stripe: &mut [Poly128],
    out_stripe: &mut [Poly128],
    par_base: *mut Poly128,
    spectra: &[Poly128],
    cols: usize,
    rows: usize,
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
    let col_bytes = rows * Poly128::NUM_BYTES;

    alg1_fwd_inner_bytes(Poly128::as_bytes_mut(stripe), stripe_cols, col_bytes, 3, 2 + b);
    alg1_fwd_top(stripe, rows);

    for blk in 0..parity_blocks {
        let spec_blk = &spectra[blk * cols..(blk + 1) * cols];
        let target: &mut [Poly128] = if blk + 1 < parity_blocks {
            for t in 0..num_tiles {
                let base_freq = t * half_t;
                let o0 = (2 * t) * rows;
                let o1 = (2 * t + 1) * rows;
                let o2 = (2 * num_tiles + 2 * t) * rows;
                let o3 = (2 * num_tiles + 2 * t + 1) * rows;
                Poly128::scale_slice(&stripe[o0..o0 + rows], &mut out_stripe[o0..o0 + rows], spec_blk[base_freq + s]);
                Poly128::scale_slice(&stripe[o1..o1 + rows], &mut out_stripe[o1..o1 + rows], spec_blk[base_freq + sp]);
                Poly128::scale_slice(&stripe[o2..o2 + rows], &mut out_stripe[o2..o2 + rows], spec_blk[half_n + base_freq + s]);
                Poly128::scale_slice(&stripe[o3..o3 + rows], &mut out_stripe[o3..o3 + rows], spec_blk[half_n + base_freq + sp]);
            }
            out_stripe
        } else {
            for t in 0..num_tiles {
                let base_freq = t * half_t;
                let o0 = (2 * t) * rows;
                let o1 = (2 * t + 1) * rows;
                let o2 = (2 * num_tiles + 2 * t) * rows;
                let o3 = (2 * num_tiles + 2 * t + 1) * rows;
                Poly128::scale_slice_inplace(&mut stripe[o0..o0 + rows], spec_blk[base_freq + s]);
                Poly128::scale_slice_inplace(&mut stripe[o1..o1 + rows], spec_blk[base_freq + sp]);
                Poly128::scale_slice_inplace(&mut stripe[o2..o2 + rows], spec_blk[half_n + base_freq + s]);
                Poly128::scale_slice_inplace(&mut stripe[o3..o3 + rows], spec_blk[half_n + base_freq + sp]);
            }
            stripe
        };

        alg1_inv_top(target, rows);
        alg1_inv_inner_bytes(Poly128::as_bytes_mut(target), stripe_cols, col_bytes, 2 + b, 3);
        let dst_block = unsafe { par_base.add(blk * block_elems) };
        unsafe {
            scatter_mirror_stripe_to_natural(
                target,
                dst_block,
                rows,
                tile_cols,
                half_t,
                num_tiles,
                s,
                sp,
                use_nt_parity,
            );
        }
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

/// Systematic binary QA matrix encoder implementing Algorithm 1 over `Poly128`.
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

    /// Encode a single row of length `k` into `c * k` elements `(v, u_2, ..., u_c)` via Algorithm 1.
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
            crate::field::poly128::mul_slice_poly128(&spec, mults, dst);
            inverse_transform(dst, 1);
        }
        out
    }

    /// Pure online matrix encoding (no Merkle hashing, used by Table 3 microbenchmarks).
    ///
    /// Input `witness` is column-interleaved `[col][row]` (`cols * rows` elements).
    /// Returns parity blocks `u_2, ..., u_c` in natural column order (`(c - 1) * cols * rows`).
    pub fn encode_parity(&self, witness: &[Poly128], rows: usize) -> AlignedBuf<Poly128> {
        let cols = self.cols();
        assert_eq!(witness.len(), cols * rows);
        if let Some((tile_cols, num_tiles)) = choose_alg1_tiling(cols, rows, Poly128::NUM_BYTES) {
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
        if let Some((tile_cols, num_tiles)) = choose_alg1_tiling(cols, rows, Poly128::NUM_BYTES) {
            self.encode_and_commit_tiled::<H>(witness, rows, tile_cols, num_tiles, domain)
        } else {
            let parity = self.encode_row_blocked_parity_only(witness, rows);
            let tree = MerkleTree::<H>::new_split(witness, &parity, rows, domain);
            (parity, tree)
        }
    }

    /// Shared Stage 2 for 2-factor tiled Algorithm 1: parallel mirror-stripe upper transform,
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

        work.par_chunks_mut(stripe_chunk * stripe_elems)
            .enumerate()
            .for_each(|(task, work_group)| {
                let p_base_idx = task * stripe_chunk;
                let mut out_stripe = if parity_blocks > 1 {
                    AlignedBuf::<Poly128>::new_zeroed(stripe_elems)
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
                            &mut out_stripe,
                            par_base,
                            spectra,
                            cols,
                            rows,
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

    /// Pure 2-factor tiled Algorithm 1 without Merkle hashing.
    fn encode_tiled_parity_only(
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

        // Stage 1: per tile, run Algorithm 1 inner layers 2..=a and scatter into mirror stripes.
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
                        alg1_fwd_inner_bytes(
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
        self.run_tiled_stage2(&mut work, &mut parity, rows, tile_cols, num_tiles, use_nt_parity);
        drop(work);
        let mut parity = unsafe { parity.assume_init() };

        // Stage 3: per natural parity tile `(blk, t)`, run Algorithm 1 inverse inner layers `a..=2`.
        parity.par_chunks_exact_mut(tile_elems).for_each(|tile| {
            alg1_inv_inner_bytes(Poly128::as_bytes_mut(tile), tile_cols, col_bytes, a, 2);
        });
        parity
    }

    /// Fused 2-factor tiled Algorithm 1 + natural-order domain-separated Merkle tree construction.
    fn encode_and_commit_tiled<H: HashSpec>(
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
        let (mut subtrees, subtree_log) = MerkleTree::<H>::allocate_arena(total_leaves, subtree_log);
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

        // Stage 1: FUSED systematic Merkle subtree hashing + Algorithm 1 inner layers + mirror scatter.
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
                        alg1_fwd_inner_bytes(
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
        self.run_tiled_stage2(&mut work, &mut parity, rows, tile_cols, num_tiles, use_nt_parity);
        drop(work);
        let mut parity = unsafe { parity.assume_init() };

        // Stage 3: FUSED Algorithm 1 inverse inner layers + natural-order parity Merkle subtrees.
        {
            let par_arena = &mut subtrees[2 * cols..];
            parity
                .par_chunks_exact_mut(tile_elems)
                .zip(par_arena.par_chunks_exact_mut(tile_digests))
                .enumerate()
                .for_each(|(global_t, (tile, arena_slice))| {
                    alg1_inv_inner_bytes(Poly128::as_bytes_mut(tile), tile_cols, col_bytes, a, 2);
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

    /// Direct / row-blocked Algorithm 1 parity encoding for small or tall matrices.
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
                write_slice(&mut parity[blk * block_elems..(blk + 1) * block_elems], &buf);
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

/// Scatter mirror stripe `(s, sp)` (`4 * num_tiles` columns) back into natural column order.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn scatter_mirror_stripe_to_natural(
    stripe: &[Poly128],
    natural_block_base: *mut Poly128,
    rows: usize,
    tile_cols: usize,
    half_t: usize,
    num_tiles: usize,
    s: usize,
    sp: usize,
    non_temporal: bool,
) {
    let col_bytes = rows * Poly128::NUM_BYTES;
    let src = stripe.as_ptr();
    let dst_offsets = [s, sp, half_t + s, half_t + sp];
    for t in 0..num_tiles {
        let tile_dst = unsafe { natural_block_base.add(t * tile_cols * rows) };
        let tile_src = unsafe { src.add(4 * t * rows) };
        for (slot, &col_off) in dst_offsets.iter().enumerate() {
            unsafe {
                let src_p = tile_src.add(slot * rows);
                let dst_p = tile_dst.add(col_off * rows);
                if non_temporal {
                    stream_copy_bytes(src_p.cast::<u8>(), dst_p.cast::<u8>(), col_bytes);
                } else {
                    core::ptr::copy_nonoverlapping(src_p, dst_p, rows);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::hash::{Blake3Hash, Sha256Hash};

    fn naive_tensor_transform<const FORWARD: bool>(values: &mut [Poly128], width: usize) {
        let n = values.len() / width;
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
                        for (x, y) in lo.iter_mut().zip(hi) {
                            let wy = y.mul_omega();
                            let xn = *x + wy;
                            *y = xn + *y;
                            *x = xn;
                        }
                    } else {
                        for (x, y) in lo.iter_mut().zip(hi) {
                            let s = *x + *y;
                            *x += s.mul_omega();
                            *y = s;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn alg1_matches_tensor_definition_across_sizes_and_widths() {
        let mut rng = StdRng::seed_from_u64(0xA161_0001);
        for &(n, w) in &[
            (2, 1),
            (4, 1),
            (8, 1),
            (16, 1),
            (32, 1),
            (64, 1),
            (1024, 1),
            (4, 4),
            (16, 8),
            (64, 32),
            (256, 32),
            (128, 64),
        ] {
            let input: Vec<Poly128> = (0..n * w).map(|_| Poly128::random(&mut rng)).collect();
            let mut got_fwd = input.clone();
            forward_transform(&mut got_fwd, w);
            let mut ref_fwd = input.clone();
            naive_tensor_transform::<true>(&mut ref_fwd, w);
            assert_eq!(got_fwd, ref_fwd, "fwd mismatch n={n} w={w}");

            let mut got_inv = got_fwd.clone();
            inverse_transform(&mut got_inv, w);
            assert_eq!(got_inv, input, "inv roundtrip mismatch n={n} w={w}");

            if w == 1 {
                let mut got_tr = input.clone();
                transpose_inverse_transform(&mut got_tr);
                // Check <F^{-1} x, y> == <x, (F^{-1})^T y>
                let x: Vec<Poly128> = (0..n).map(|_| Poly128::random(&mut rng)).collect();
                let mut inv_x = x.clone();
                inverse_transform(&mut inv_x, 1);
                let lhs: Poly128 = inv_x.iter().zip(&input).map(|(&a, &b)| a * b).sum();
                let rhs: Poly128 = x.iter().zip(&got_tr).map(|(&a, &b)| a * b).sum();
                assert_eq!(lhs, rhs, "transpose adjoint mismatch n={n}");
            }
        }
    }

    #[test]
    fn alg1_cache_blocked_inner_matches_direct_across_eta_and_widths() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(0xA161_F05E);
        for &col_bytes in &[1usize, 15, 16, 48, 64, 80, 128, 512] {
            for start_eta in 2..=4 {
                let max_end = if col_bytes >= 128 { 8 } else { 7 };
                for end_eta in start_eta..=max_end {
                    let n_cols = (1usize << end_eta).max(16);
                    let mut input = vec![0u8; n_cols * col_bytes];
                    rng.fill_bytes(&mut input);

                    let mut got_fwd = input.clone();
                    let mut ref_fwd = input.clone();
                    alg1_fwd_inner_bytes(&mut got_fwd, n_cols, col_bytes, start_eta, end_eta);
                    unsafe {
                        run_layer_range::<true>(ref_fwd.as_mut_ptr(), n_cols, col_bytes, start_eta, end_eta);
                    }
                    assert_eq!(
                        got_fwd, ref_fwd,
                        "fwd inner mismatch col_bytes={col_bytes} eta={start_eta}..={end_eta}"
                    );

                    let mut got_inv = got_fwd.clone();
                    let mut ref_inv = got_fwd.clone();
                    alg1_inv_inner_bytes(&mut got_inv, n_cols, col_bytes, end_eta, start_eta);
                    unsafe {
                        run_layer_range::<false>(ref_inv.as_mut_ptr(), n_cols, col_bytes, start_eta, end_eta);
                    }
                    assert_eq!(
                        got_inv, ref_inv,
                        "inv inner mismatch col_bytes={col_bytes} eta={end_eta}..={start_eta}"
                    );
                    assert_eq!(
                        got_inv, input,
                        "roundtrip inner mismatch col_bytes={col_bytes} eta={start_eta}..={end_eta}"
                    );
                }
            }
        }
    }

    #[test]
    fn alg1_tiled_pure_and_fused_merkle_match_row_encode() {
        let mut rng = StdRng::seed_from_u64(0xA161_0002);
        for &(log_cols, log_inv_rate, rows, forced) in &[
            (6usize, 1usize, 8usize, None),
            (8, 2, 16, Some((16, 16))),
            (9, 2, 32, Some((32, 16))),
            (12, 1, 32, None),
            (12, 2, 32, None),
        ] {
            let cols = 1usize << log_cols;
            let inv_rate = 1usize << log_inv_rate;
            let spectra: Vec<Poly128> = (0..(inv_rate - 1) * cols)
                .map(|_| Poly128::random(&mut rng))
                .collect();
            let witness: Vec<Poly128> = (0..cols * rows)
                .map(|_| Poly128::random(&mut rng))
                .collect();
            let enc = QaEncoder::new(log_cols, log_inv_rate, spectra);
            let domain = TreeDomain::outer_main(Poly128::NUM_BYTES, rows);

            let (parity, tree_b3) = if let Some((tc, nt)) = forced {
                enc.encode_and_commit_tiled::<Blake3Hash>(&witness, rows, tc, nt, domain)
            } else {
                enc.encode_and_commit::<Blake3Hash>(&witness, rows, domain)
            };
            let pure_parity = if let Some((tc, nt)) = forced {
                enc.encode_tiled_parity_only(&witness, rows, tc, nt)
            } else {
                enc.encode_parity(&witness, rows)
            };
            assert_eq!(&*parity, &*pure_parity);

            // Check against row-by-row reference encoding
            let mut expected_parity = Poly128::zero_vec((inv_rate - 1) * cols * rows);
            for r in 0..rows {
                let row: Vec<Poly128> = (0..cols).map(|c| witness[c * rows + r]).collect();
                let encoded = enc.encode_row(&row);
                for (c, &val) in encoded.iter().enumerate().skip(cols) {
                    expected_parity[(c - cols) * rows + r] = val;
                }
            }
            assert_eq!(&*parity, &expected_parity);

            // Fused tree root equals fresh split tree root for both BLAKE3 and SHA-256
            let ref_b3 = MerkleTree::<Blake3Hash>::new_split(&witness, &expected_parity, rows, domain);
            assert_eq!(tree_b3.root(), ref_b3.root());

            let (_, tree_sha) = if let Some((tc, nt)) = forced {
                enc.encode_and_commit_tiled::<Sha256Hash>(&witness, rows, tc, nt, domain)
            } else {
                enc.encode_and_commit::<Sha256Hash>(&witness, rows, domain)
            };
            let ref_sha = MerkleTree::<Sha256Hash>::new_split(&witness, &expected_parity, rows, domain);
            assert_eq!(tree_sha.root(), ref_sha.root());
        }
    }
}
