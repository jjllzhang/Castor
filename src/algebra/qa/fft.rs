//! Pure-XOR cache-blocked column kernels and Algorithm 1 multivariate FFT / IFFT (§4.2).

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
use p3_maybe_rayon::prelude::*;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
use super::rayon_threads;
use crate::algebra::fields::{BinaryField, Poly128};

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
        unsafe { ptr.cast::<Self>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store(ptr: *mut u8, val: Self) {
        unsafe { ptr.cast::<Self>().write_unaligned(val) }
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
            let y = if FWD {
                fwd_mirror_8(x)
            } else {
                inv_mirror_8(x)
            };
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
pub(super) unsafe fn run_layer_range<const FWD: bool>(
    base: *mut u8,
    n_cols: usize,
    col_bytes: usize,
    low_eta: usize,
    high_eta: usize,
) {
    if FWD {
        for eta in low_eta..=high_eta {
            if eta == 2 {
                unsafe {
                    run_1layer_quad::<true>(base, n_cols, col_bytes);
                }
            } else {
                unsafe {
                    run_1layer_mirror::<true>(base, n_cols, col_bytes, eta);
                }
            }
        }
    } else {
        for eta in (low_eta..=high_eta).rev() {
            if eta == 2 {
                unsafe {
                    run_1layer_quad::<false>(base, n_cols, col_bytes);
                }
            } else {
                unsafe {
                    run_1layer_mirror::<false>(base, n_cols, col_bytes, eta);
                }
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
                run_layer_range::<true>(
                    base.add(blk * col_bytes),
                    sub_cols,
                    col_bytes,
                    start_eta,
                    split_eta,
                );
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
                run_layer_range::<false>(
                    base.add(blk * col_bytes),
                    sub_cols,
                    col_bytes,
                    end_eta,
                    split_eta,
                );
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
        use core::arch::x86_64::_mm512_xor_si512;

        use crate::algebra::fields::poly128::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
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
        use core::arch::x86_64::_mm512_xor_si512;

        use crate::algebra::fields::poly128::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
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
    use core::arch::x86_64::*;

    use crate::algebra::fields::poly128::avx512::{
        broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
    };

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
    unsafe fn fwd_top_range(
        p0: *mut Poly128,
        p1: *mut Poly128,
        half: usize,
        i_start: usize,
        i_end: usize,
    ) {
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
    use core::arch::x86_64::*;

    use crate::algebra::fields::poly128::avx512::{
        broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
    };

    #[inline]
    unsafe fn inv_top_range(
        p0: *mut Poly128,
        p1: *mut Poly128,
        half: usize,
        i_start: usize,
        i_end: usize,
    ) {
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
