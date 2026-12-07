//! SIMD (AVX-512 VPCLMULQDQ + GFNI + VBMI) and portable arithmetic kernels for `F4Poly*`.
//!
//! All `F4Poly*` types store two bit planes `(a, b)` representing `a(X) + ω·b(X)` modulo:
//! - `F4Poly128`: X^64 + X^21 + X^2 + ω
//! - `F4Poly64`:  Y^32 + Y^3  + Y   + ω
//! - `F4Poly32`:  Z^16 + Z^3  + Z   + ω
//! - `F4Poly16`:  W^8  + W^3  + W   + ω

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
use core::arch::x86_64::*;
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
use core::mem::transmute;

use super::{F4Poly16, F4Poly32, F4Poly64, F4Poly128};

// ============================================================================
// Portable carryless multiplication fallback (used on non-PCLMULQDQ targets)
// ============================================================================

#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
#[inline]
fn clmul_u64_portable(a: u64, b: u64) -> u128 {
    let a = u128::from(a);
    let mut res = 0u128;
    let mut y = b;
    while y != 0 {
        let bit = y.trailing_zeros();
        res ^= a << bit;
        y &= y - 1;
    }
    res
}

#[allow(dead_code)]
#[inline]
pub(crate) fn clmul_u32_portable(a: u32, b: u32) -> u64 {
    let a = u64::from(a);
    let mut res = 0u64;
    let mut y = b;
    while y != 0 {
        let bit = y.trailing_zeros();
        res ^= a << bit;
        y &= y - 1;
    }
    res
}

#[inline]
pub(crate) fn clmul_u16_portable(a: u16, b: u16) -> u32 {
    let a = u32::from(a);
    let mut res = 0u32;
    let mut y = b;
    while y != 0 {
        let bit = y.trailing_zeros();
        res ^= a << bit;
        y &= y - 1;
    }
    res
}

#[inline]
pub(crate) fn clmul_u8_portable(a: u8, b: u8) -> u16 {
    let a = u16::from(a);
    let mut res = 0u16;
    let mut y = b;
    while y != 0 {
        let bit = y.trailing_zeros();
        res ^= a << bit;
        y &= y - 1;
    }
    res
}

// ============================================================================
// Scalar F4Poly16 / F4Poly32 / F4Poly64 / F4Poly128 multiplication & squaring
// ============================================================================

/// Multiply two `F4Poly16` elements modulo `W^8 + W^3 + W + ω`.
#[inline(always)]
pub(crate) fn mul_16_scalar(x: u16, y: u16) -> u16 {
    let a = x as u8;
    let b = (x >> 8) as u8;
    let c = y as u8;
    let d = (y >> 8) as u8;
    let z0 = clmul_u8_portable(a, c);
    let z2 = clmul_u8_portable(b, d);
    let z1 = clmul_u8_portable(a ^ b, c ^ d);
    let cp = z0 ^ z2;
    let op = z1 ^ z0;
    let la = cp as u8;
    let ha = (cp >> 8) as u8;
    let lb = op as u8;
    let hb = (op >> 8) as u8;
    let ua = ha ^ (ha >> 5) ^ (ha >> 7);
    let ub = hb ^ (hb >> 5) ^ (hb >> 7);
    let ra = la ^ (ua << 3) ^ (ua << 1) ^ ub;
    let rb = lb ^ (ub << 3) ^ (ub << 1) ^ ua ^ ub;
    u16::from(ra) | (u16::from(rb) << 8)
}

/// Square an `F4Poly16` element: `(a + ωb)^2 = (a^2 + b^2) + ω·b^2`.
#[inline(always)]
pub(crate) fn square_16_scalar(x: u16) -> u16 {
    let a = x as u8;
    let b = (x >> 8) as u8;
    let z0 = clmul_u8_portable(a, a);
    let z2 = clmul_u8_portable(b, b);
    let cp = z0 ^ z2;
    let op = z2;
    let la = cp as u8;
    let ha = (cp >> 8) as u8;
    let lb = op as u8;
    let hb = (op >> 8) as u8;
    let ua = ha ^ (ha >> 5) ^ (ha >> 7);
    let ub = hb ^ (hb >> 5) ^ (hb >> 7);
    let ra = la ^ (ua << 3) ^ (ua << 1) ^ ub;
    let rb = lb ^ (ub << 3) ^ (ub << 1) ^ ua ^ ub;
    u16::from(ra) | (u16::from(rb) << 8)
}

/// Multiply two `F4Poly32` elements modulo `Z^16 + Z^3 + Z + ω`.
#[inline(always)]
pub(crate) fn mul_32_scalar(x: u32, y: u32) -> u32 {
    let a = x as u16;
    let b = (x >> 16) as u16;
    let c = y as u16;
    let d = (y >> 16) as u16;
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    let (cp, op) = unsafe {
        let vx = _mm_set_epi64x(i64::from(b), i64::from(a));
        let vy = _mm_set_epi64x(i64::from(d), i64::from(c));
        let z0 = _mm_clmulepi64_si128::<0x00>(vx, vy);
        let z2 = _mm_clmulepi64_si128::<0x11>(vx, vy);
        let sx = _mm_xor_si128(vx, _mm_srli_si128::<8>(vx));
        let sy = _mm_xor_si128(vy, _mm_srli_si128::<8>(vy));
        let z1 = _mm_clmulepi64_si128::<0x00>(sx, sy);
        let cp = _mm_cvtsi128_si64(_mm_xor_si128(z0, z2)) as u32;
        let op = _mm_cvtsi128_si64(_mm_xor_si128(z1, z0)) as u32;
        (cp, op)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    let (cp, op) = {
        let z0 = clmul_u16_portable(a, c);
        let z2 = clmul_u16_portable(b, d);
        let z1 = clmul_u16_portable(a ^ b, c ^ d);
        (z0 ^ z2, z1 ^ z0)
    };
    let la = cp as u16;
    let ha = (cp >> 16) as u16;
    let lb = op as u16;
    let hb = (op >> 16) as u16;
    let ua = ha ^ (ha >> 13) ^ (ha >> 15);
    let ub = hb ^ (hb >> 13) ^ (hb >> 15);
    let ra = la ^ (ua << 3) ^ (ua << 1) ^ ub;
    let rb = lb ^ (ub << 3) ^ (ub << 1) ^ ua ^ ub;
    u32::from(ra) | (u32::from(rb) << 16)
}

/// Square an `F4Poly32` element.
#[inline(always)]
pub(crate) fn square_32_scalar(x: u32) -> u32 {
    let a = x as u16;
    let b = (x >> 16) as u16;
    let z0 = clmul_u16_portable(a, a);
    let z2 = clmul_u16_portable(b, b);
    let cp = z0 ^ z2;
    let op = z2;
    let la = cp as u16;
    let ha = (cp >> 16) as u16;
    let lb = op as u16;
    let hb = (op >> 16) as u16;
    let ua = ha ^ (ha >> 13) ^ (ha >> 15);
    let ub = hb ^ (hb >> 13) ^ (hb >> 15);
    let ra = la ^ (ua << 3) ^ (ua << 1) ^ ub;
    let rb = lb ^ (ub << 3) ^ (ub << 1) ^ ua ^ ub;
    u32::from(ra) | (u32::from(rb) << 16)
}

/// Multiply two `F4Poly64` elements modulo `Y^32 + Y^3 + Y + ω`.
#[inline(always)]
pub(crate) fn mul_64_scalar(x: u64, y: u64) -> u64 {
    let a = x as u32;
    let b = (x >> 32) as u32;
    let c = y as u32;
    let d = (y >> 32) as u32;
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    let (cp, op) = unsafe {
        let vx = _mm_set_epi64x(i64::from(b), i64::from(a));
        let vy = _mm_set_epi64x(i64::from(d), i64::from(c));
        let z0 = _mm_clmulepi64_si128::<0x00>(vx, vy);
        let z2 = _mm_clmulepi64_si128::<0x11>(vx, vy);
        let sx = _mm_xor_si128(vx, _mm_srli_si128::<8>(vx));
        let sy = _mm_xor_si128(vy, _mm_srli_si128::<8>(vy));
        let z1 = _mm_clmulepi64_si128::<0x00>(sx, sy);
        let cp = _mm_cvtsi128_si64(_mm_xor_si128(z0, z2)) as u64;
        let op = _mm_cvtsi128_si64(_mm_xor_si128(z1, z0)) as u64;
        (cp, op)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    let (cp, op) = {
        let z0 = clmul_u32_portable(a, c);
        let z2 = clmul_u32_portable(b, d);
        let z1 = clmul_u32_portable(a ^ b, c ^ d);
        (z0 ^ z2, z1 ^ z0)
    };
    reduce_64_scalar(cp, op)
}

#[inline(always)]
pub(crate) fn reduce_64_scalar(cp: u64, op: u64) -> u64 {
    let la = cp as u32;
    let ha = (cp >> 32) as u32;
    let lb = op as u32;
    let hb = (op >> 32) as u32;
    let ua = ha ^ (ha >> 29) ^ (ha >> 31);
    let ub = hb ^ (hb >> 29) ^ (hb >> 31);
    let ra = la ^ (ua << 3) ^ (ua << 1) ^ ub;
    let rb = lb ^ (ub << 3) ^ (ub << 1) ^ ua ^ ub;
    u64::from(ra) | (u64::from(rb) << 32)
}

/// Square an `F4Poly64` element modulo `Y^32 + Y^3 + Y + ω`.
#[inline(always)]
pub(crate) fn square_64_scalar(x: u64) -> u64 {
    let a = x as u32;
    let b = (x >> 32) as u32;
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    let (cp, op) = unsafe {
        let vx = _mm_set_epi64x(i64::from(b), i64::from(a));
        let z0 = _mm_clmulepi64_si128::<0x00>(vx, vx);
        let z2 = _mm_clmulepi64_si128::<0x11>(vx, vx);
        let cp = _mm_cvtsi128_si64(_mm_xor_si128(z0, z2)) as u64;
        let op = _mm_cvtsi128_si64(z2) as u64;
        (cp, op)
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    let (cp, op) = {
        let z0 = clmul_u32_portable(a, a);
        let z2 = clmul_u32_portable(b, b);
        (z0 ^ z2, z2)
    };
    reduce_64_scalar(cp, op)
}

/// Reduce `(low, high)` in SSE lane `(a, b)` modulo `X^64 + X^21 + X^2 + ω`.
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[inline(always)]
pub(crate) unsafe fn reduce_128_sse(low: __m128i, high: __m128i) -> __m128i {
    unsafe {
        let u = _mm_xor_si128(
            high,
            _mm_xor_si128(_mm_srli_epi64::<43>(high), _mm_srli_epi64::<62>(high)),
        );
        let swapped = _mm_shuffle_epi32::<0x4e>(u);
        let u_omega = _mm_xor_si128(swapped, _mm_slli_si128::<8>(swapped));
        let t = _mm_xor_si128(
            low,
            _mm_xor_si128(_mm_slli_epi64::<21>(u), _mm_slli_epi64::<2>(u)),
        );
        _mm_xor_si128(t, u_omega)
    }
}

/// Multiply two `F4Poly128` elements modulo `X^64 + X^21 + X^2 + ω`.
#[inline(always)]
pub(crate) fn mul_128_scalar(x: u128, y: u128) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        let left = transmute::<u128, __m128i>(x);
        let right = transmute::<u128, __m128i>(y);
        let constant = _mm_clmulepi64_si128::<0x00>(left, right);
        let quadratic = _mm_clmulepi64_si128::<0x11>(left, right);
        let left_sum = _mm_xor_si128(left, _mm_srli_si128::<8>(left));
        let right_sum = _mm_xor_si128(right, _mm_srli_si128::<8>(right));
        let mixed = _mm_clmulepi64_si128::<0x00>(left_sum, right_sum);
        let constant_plane = _mm_xor_si128(constant, quadratic);
        let omega_plane = _mm_xor_si128(mixed, constant);
        let low = _mm_unpacklo_epi64(constant_plane, omega_plane);
        let high = _mm_unpackhi_epi64(constant_plane, omega_plane);
        transmute::<__m128i, u128>(reduce_128_sse(low, high))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    {
        let a = x as u64;
        let b = (x >> 64) as u64;
        let c = y as u64;
        let d = (y >> 64) as u64;
        let z0 = clmul_u64_portable(a, c);
        let z2 = clmul_u64_portable(b, d);
        let z1 = clmul_u64_portable(a ^ b, c ^ d);
        let cp = z0 ^ z2;
        let op = z1 ^ z0;
        let la = cp as u64;
        let ha = (cp >> 64) as u64;
        let lb = op as u64;
        let hb = (op >> 64) as u64;
        let ua = ha ^ (ha >> 43) ^ (ha >> 62);
        let ub = hb ^ (hb >> 43) ^ (hb >> 62);
        let ra = la ^ (ua << 21) ^ (ua << 2) ^ ub;
        let rb = lb ^ (ub << 21) ^ (ub << 2) ^ ua ^ ub;
        u128::from(ra) | (u128::from(rb) << 64)
    }
}

/// Square an `F4Poly128` element modulo `X^64 + X^21 + X^2 + ω` using only 2 CLMULs.
#[inline(always)]
pub(crate) fn square_128_scalar(x: u128) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        let v = transmute::<u128, __m128i>(x);
        let z0 = _mm_clmulepi64_si128::<0x00>(v, v);
        let z2 = _mm_clmulepi64_si128::<0x11>(v, v);
        let constant_plane = _mm_xor_si128(z0, z2);
        let omega_plane = z2;
        let low = _mm_unpacklo_epi64(constant_plane, omega_plane);
        let high = _mm_unpackhi_epi64(constant_plane, omega_plane);
        transmute::<__m128i, u128>(reduce_128_sse(low, high))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    {
        mul_128_scalar(x, x)
    }
}

// ============================================================================
// AVX-512 VPCLMULQDQ Kernels (4-wide F4Poly128, 4-wide F4Poly64, Deferred Acc)
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
pub(crate) mod avx512 {
    use core::arch::x86_64::*;
    use core::mem::transmute;

    use super::reduce_128_sse;
    use crate::field::{F4Poly64, F4Poly128};

    #[inline(always)]
    pub(crate) unsafe fn load_128x4(ptr: *const F4Poly128) -> __m512i {
        unsafe { _mm512_loadu_si512(ptr.cast()) }
    }

    #[inline(always)]
    pub(crate) unsafe fn store_128x4(ptr: *mut F4Poly128, v: __m512i) {
        unsafe { _mm512_storeu_si512(ptr.cast(), v) }
    }

    #[inline(always)]
    pub(crate) unsafe fn broadcast_128x4(val: F4Poly128) -> __m512i {
        unsafe { _mm512_broadcast_i32x4(transmute::<u128, __m128i>(val.0)) }
    }

    #[inline(always)]
    pub(crate) unsafe fn prep_sum_128x4(v: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(v, _mm512_bsrli_epi128::<8>(v)) }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_omega_128x4(planes: __m512i) -> __m512i {
        unsafe {
            let swapped = _mm512_shuffle_epi32::<0x4e>(planes);
            _mm512_xor_si512(swapped, _mm512_bslli_epi128::<8>(swapped))
        }
    }

    /// 1-pass 0-CLMUL linear reduction modulo `X^64 + X^21 + X^2 + ω` across 4 lanes.
    #[inline(always)]
    pub(crate) unsafe fn reduce_128x4(low: __m512i, high: __m512i) -> __m512i {
        unsafe {
            let u = _mm512_ternarylogic_epi64::<0x96>(
                high,
                _mm512_srli_epi64::<43>(high),
                _mm512_srli_epi64::<62>(high),
            );
            let swapped = _mm512_shuffle_epi32::<0x4e>(u);
            let t = _mm512_ternarylogic_epi64::<0x96>(
                low,
                _mm512_slli_epi64::<21>(u),
                _mm512_slli_epi64::<2>(u),
            );
            _mm512_ternarylogic_epi64::<0x96>(t, swapped, _mm512_bslli_epi128::<8>(swapped))
        }
    }

    /// Multiply 4 `F4Poly128` lanes using 3 `VPCLMULQDQ` + 0-CLMUL reduction.
    #[inline(always)]
    pub(crate) unsafe fn mul_128x4_prepped(
        left: __m512i,
        right: __m512i,
        right_sum: __m512i,
    ) -> __m512i {
        unsafe {
            let constant = _mm512_clmulepi64_epi128::<0x00>(left, right);
            let quadratic = _mm512_clmulepi64_epi128::<0x11>(left, right);
            let left_sum = _mm512_xor_si512(left, _mm512_bsrli_epi128::<8>(left));
            let mixed = _mm512_clmulepi64_epi128::<0x00>(left_sum, right_sum);
            let constant_plane = _mm512_xor_si512(constant, quadratic);
            let omega_plane = _mm512_xor_si512(mixed, constant);
            let low = _mm512_unpacklo_epi64(constant_plane, omega_plane);
            let high = _mm512_unpackhi_epi64(constant_plane, omega_plane);
            reduce_128x4(low, high)
        }
    }

    /// Multiply 4 `F4Poly128` lanes when neither operand is precomputed.
    #[inline(always)]
    pub(crate) unsafe fn mul_128x4(left: __m512i, right: __m512i) -> __m512i {
        unsafe { mul_128x4_prepped(left, right, prep_sum_128x4(right)) }
    }

    /// Square 4 `F4Poly128` lanes using 2 `VPCLMULQDQ` + 0-CLMUL reduction.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) unsafe fn square_128x4(v: __m512i) -> __m512i {
        unsafe {
            let z0 = _mm512_clmulepi64_epi128::<0x00>(v, v);
            let z2 = _mm512_clmulepi64_epi128::<0x11>(v, v);
            let constant_plane = _mm512_xor_si512(z0, z2);
            let low = _mm512_unpacklo_epi64(constant_plane, z2);
            let high = _mm512_unpackhi_epi64(constant_plane, z2);
            reduce_128x4(low, high)
        }
    }

    /// Deferred-reduction Karatsuba accumulator for 4 parallel `F4Poly128` lanes.
    ///
    /// Accumulates unreduced `(z0, z2, z1)` products across arbitrarily many terms and performs
    /// modular reduction only once at the end.
    #[derive(Clone, Copy)]
    pub(crate) struct Acc128x4 {
        pub(crate) c: __m512i,
        pub(crate) q: __m512i,
        pub(crate) m: __m512i,
    }

    impl Acc128x4 {
        #[inline(always)]
        pub(crate) unsafe fn zero() -> Self {
            unsafe {
                let z = _mm512_setzero_si512();
                Self { c: z, q: z, m: z }
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn mac_prepped(
            &mut self,
            left: __m512i,
            right: __m512i,
            right_sum: __m512i,
        ) {
            unsafe {
                let c = _mm512_clmulepi64_epi128::<0x00>(left, right);
                let q = _mm512_clmulepi64_epi128::<0x11>(left, right);
                let left_sum = _mm512_xor_si512(left, _mm512_bsrli_epi128::<8>(left));
                let m = _mm512_clmulepi64_epi128::<0x00>(left_sum, right_sum);
                self.c = _mm512_xor_si512(self.c, c);
                self.q = _mm512_xor_si512(self.q, q);
                self.m = _mm512_xor_si512(self.m, m);
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn mac(&mut self, left: __m512i, right: __m512i) {
            unsafe { self.mac_prepped(left, right, prep_sum_128x4(right)) }
        }

        #[allow(dead_code)]
        #[inline(always)]
        pub(crate) unsafe fn merge(&mut self, other: Self) {
            unsafe {
                self.c = _mm512_xor_si512(self.c, other.c);
                self.q = _mm512_xor_si512(self.q, other.q);
                self.m = _mm512_xor_si512(self.m, other.m);
            }
        }

        /// Reduce each of the 4 lanes independently into 4 `F4Poly128` elements.
        #[inline(always)]
        pub(crate) unsafe fn reduce(self) -> __m512i {
            unsafe {
                let constant_plane = _mm512_xor_si512(self.c, self.q);
                let omega_plane = _mm512_xor_si512(self.m, self.c);
                let low = _mm512_unpacklo_epi64(constant_plane, omega_plane);
                let high = _mm512_unpackhi_epi64(constant_plane, omega_plane);
                reduce_128x4(low, high)
            }
        }

        /// Sum all 4 lanes horizontally before paying for a single 128-bit modular reduction.
        #[inline(always)]
        pub(crate) unsafe fn reduce_horizontal(self) -> F4Poly128 {
            unsafe {
                let cp = _mm512_xor_si512(self.c, self.q);
                let op = _mm512_xor_si512(self.m, self.c);
                let low = _mm512_unpacklo_epi64(cp, op);
                let high = _mm512_unpackhi_epi64(cp, op);
                let xor4 = |v: __m512i| -> __m128i {
                    let lo256 = _mm512_castsi512_si256(v);
                    let hi256 = _mm512_extracti64x4_epi64::<1>(v);
                    let x256 = _mm256_xor_si256(lo256, hi256);
                    let lo128 = _mm256_castsi256_si128(x256);
                    let hi128 = _mm256_extracti128_si256::<1>(x256);
                    _mm_xor_si128(lo128, hi128)
                };
                F4Poly128(transmute::<__m128i, u128>(reduce_128_sse(
                    xor4(low),
                    xor4(high),
                )))
            }
        }
    }

    /// Reduce 4 lanes of `F4Poly64` (each lane holds 64-bit `cp` in low 64? No: `low`/`high`
    /// hold `[la, lb]` and `[ha, hb]` as u32-in-u64? Better: `cp` and `op` are 64-bit per lane
    /// in low/high 64 bits of each 128-bit lane!).
    ///
    /// Here `cp_op` has 4 lanes of `(cp: u64, op: u64)` where `cp` is degree < 63 and `op` is degree < 63.
    #[inline(always)]
    pub(crate) unsafe fn mul_64x4_prepped(
        left_64: __m512i,  // 4 lanes of (a: u64 < 2^32, b: u64 < 2^32)
        right_64: __m512i, // 4 lanes of (c: u64 < 2^32, d: u64 < 2^32)
        right_sum: __m512i,
    ) -> __m256i {
        unsafe {
            let z0 = _mm512_clmulepi64_epi128::<0x00>(left_64, right_64);
            let z2 = _mm512_clmulepi64_epi128::<0x11>(left_64, right_64);
            let left_sum = _mm512_xor_si512(left_64, _mm512_bsrli_epi128::<8>(left_64));
            let z1 = _mm512_clmulepi64_epi128::<0x00>(left_sum, right_sum);
            // Each lane has a 64-bit value in its low qword (degree <= 62):
            // cp = z0 ^ z2 (low 64 of each 128-bit lane), op = z1 ^ z0 (low 64).
            let cp = _mm512_xor_si512(z0, z2);
            let op = _mm512_xor_si512(z1, z0);
            // Pack (cp_lo32, op_lo32) and (cp_hi32, op_hi32) into 32-bit lanes!
            // `cp` has [la, ha, 0, 0] in each 128-bit lane; `op` has [lb, hb, 0, 0].
            // `unpacklo_epi64(cp, op)` gives `[la, ha, lb, hb]` in each 128-bit lane!
            let combined = _mm512_unpacklo_epi64(cp, op);
            // Low 32 bits of each u64 are `la, lb`; high 32 bits of each u64 are `ha, hb`.
            let high = _mm512_srli_epi64::<32>(combined); // [ha, 0, hb, 0]
            let u = _mm512_ternarylogic_epi64::<0x96>(
                high,
                _mm512_srli_epi64::<29>(high),
                _mm512_srli_epi64::<31>(high),
            );
            // u_omega in 64-bit planes: (ua, ub) -> (ub, ua ^ ub)
            let swapped = _mm512_shuffle_epi32::<0x4e>(u);
            let t = _mm512_ternarylogic_epi64::<0x96>(
                combined,
                _mm512_slli_epi64::<3>(u),
                _mm512_slli_epi64::<1>(u),
            );
            let res64 =
                _mm512_ternarylogic_epi64::<0x96>(t, swapped, _mm512_bslli_epi128::<8>(swapped));
            // Narrow each 64-bit lane to its low 32 bits -> 8 x u32 = 4 x F4Poly64 in __m256i!
            _mm512_cvtepi64_epi32(res64)
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn expand_64x4(v: __m256i) -> __m512i {
        unsafe { _mm512_cvtepu32_epi64(v) }
    }

    #[inline(always)]
    pub(crate) unsafe fn broadcast_64x4_expanded(val: F4Poly64) -> (__m512i, __m512i) {
        unsafe {
            let lo = val.0 as u32;
            let hi = (val.0 >> 32) as u32;
            let lane = _mm_set_epi64x(i64::from(hi), i64::from(lo));
            let right = _mm512_broadcast_i32x4(lane);
            let right_sum = prep_sum_128x4(right);
            (right, right_sum)
        }
    }

    pub(crate) fn scale_slice_128(src: &[F4Poly128], dst: &mut [F4Poly128], mult: F4Poly128) {
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        unsafe {
            let right = broadcast_128x4(mult);
            let right_sum = prep_sum_128x4(right);
            for (s, d) in src_chunks.iter().zip(dst_chunks) {
                let left = load_128x4(s.as_ptr());
                store_128x4(d.as_mut_ptr(), mul_128x4_prepped(left, right, right_sum));
            }
        }
        for (&s, d) in src_tail.iter().zip(dst_tail) {
            *d = s * mult;
        }
    }

    pub(crate) fn scale_slice_128_inplace(values: &mut [F4Poly128], mult: F4Poly128) {
        let (chunks, tail) = values.as_chunks_mut::<4>();
        unsafe {
            let right = broadcast_128x4(mult);
            let right_sum = prep_sum_128x4(right);
            for c in chunks {
                let left = load_128x4(c.as_ptr());
                store_128x4(c.as_mut_ptr(), mul_128x4_prepped(left, right, right_sum));
            }
        }
        for v in tail {
            *v *= mult;
        }
    }

    pub(crate) fn scale_slice_64(src: &[F4Poly64], dst: &mut [F4Poly64], mult: F4Poly64) {
        let (src_chunks, src_tail) = src.as_chunks::<4>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
        unsafe {
            let (right, right_sum) = broadcast_64x4_expanded(mult);
            for (s, d) in src_chunks.iter().zip(dst_chunks) {
                let raw = _mm256_loadu_si256(s.as_ptr().cast());
                let prod = mul_64x4_prepped(expand_64x4(raw), right, right_sum);
                _mm256_storeu_si256(d.as_mut_ptr().cast(), prod);
            }
        }
        for (&s, d) in src_tail.iter().zip(dst_tail) {
            *d = s * mult;
        }
    }

    pub(crate) fn scale_slice_64_inplace(values: &mut [F4Poly64], mult: F4Poly64) {
        let (chunks, tail) = values.as_chunks_mut::<4>();
        unsafe {
            let (right, right_sum) = broadcast_64x4_expanded(mult);
            for c in chunks {
                let raw = _mm256_loadu_si256(c.as_ptr().cast());
                let prod = mul_64x4_prepped(expand_64x4(raw), right, right_sum);
                _mm256_storeu_si256(c.as_mut_ptr().cast(), prod);
            }
        }
        for v in tail {
            *v *= mult;
        }
    }

    #[cfg(test)]
    #[allow(unused_imports)]
    pub(crate) use super::avx512_soa::*;
}

// ============================================================================
// Pure AVX-512F/BW SoA (A, B) 2-ZMM Butterfly Kernels (no VPCLMULQDQ needed)
// ============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
pub(crate) mod avx512_soa {
    use core::arch::x86_64::*;

    /// Two ZMM registers holding split bit planes `(A, B)`:
    /// - `F4Poly128`: 8 elements (u64 planes)
    /// - `F4Poly64`:  16 elements (u32 planes)
    /// - `F4Poly32`:  32 elements (u16 planes)
    /// - `F4Poly16`:  64 elements (u8 planes)
    pub(crate) type Soa512 = (__m512i, __m512i);

    /// Forward QA butterfly `(x, y) -> (x + ωy, x + ω²y)` in 4 single-cycle bitwise ops.
    #[inline(always)]
    pub(crate) unsafe fn butterfly_t_soa(x: &mut Soa512, y: &mut Soa512) {
        unsafe {
            let (xa, xb) = *x;
            let (ya, yb) = *y;
            x.0 = _mm512_xor_si512(xa, yb);
            x.1 = _mm512_ternarylogic_epi64::<0x96>(xb, ya, yb);
            y.0 = _mm512_ternarylogic_epi64::<0x96>(xa, ya, yb);
            y.1 = _mm512_xor_si512(xb, ya);
        }
    }

    /// Inverse QA butterfly `(x, y) -> (x + ω(x + y), x + y)` in 4 single-cycle bitwise ops.
    #[inline(always)]
    pub(crate) unsafe fn butterfly_u_soa(x: &mut Soa512, y: &mut Soa512) {
        unsafe {
            let (xa, xb) = *x;
            let (ya, yb) = *y;
            y.0 = _mm512_xor_si512(xa, ya);
            y.1 = _mm512_xor_si512(xb, yb);
            x.0 = _mm512_ternarylogic_epi64::<0x96>(xa, xb, yb);
            x.1 = _mm512_ternarylogic_epi64::<0x96>(xa, ya, yb);
        }
    }

    /// Transpose selector butterfly `(x, y) -> (ω²x + y, ωx + y)` in 4 single-cycle bitwise ops.
    #[inline(always)]
    pub(crate) unsafe fn butterfly_transpose_soa(x: &mut Soa512, y: &mut Soa512) {
        unsafe {
            let (xa, xb) = *x;
            let (ya, yb) = *y;
            x.0 = _mm512_ternarylogic_epi64::<0x96>(xa, xb, ya);
            x.1 = _mm512_xor_si512(xa, yb);
            y.0 = _mm512_xor_si512(xb, ya);
            y.1 = _mm512_ternarylogic_epi64::<0x96>(xa, xb, yb);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn butterfly_t_radix4_soa(
        x0: &mut Soa512,
        x1: &mut Soa512,
        x2: &mut Soa512,
        x3: &mut Soa512,
    ) {
        unsafe {
            butterfly_t_soa(x0, x2);
            butterfly_t_soa(x1, x3);
            butterfly_t_soa(x0, x1);
            butterfly_t_soa(x2, x3);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn butterfly_u_radix4_soa(
        x0: &mut Soa512,
        x1: &mut Soa512,
        x2: &mut Soa512,
        x3: &mut Soa512,
    ) {
        unsafe {
            butterfly_u_soa(x0, x1);
            butterfly_u_soa(x2, x3);
            butterfly_u_soa(x0, x2);
            butterfly_u_soa(x1, x3);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn butterfly_transpose_radix4_soa(
        x0: &mut Soa512,
        x1: &mut Soa512,
        x2: &mut Soa512,
        x3: &mut Soa512,
    ) {
        unsafe {
            butterfly_transpose_soa(x0, x1);
            butterfly_transpose_soa(x2, x3);
            butterfly_transpose_soa(x0, x2);
            butterfly_transpose_soa(x1, x3);
        }
    }

    /// 128-bit AoS <-> SoA: 1-cycle in-lane involution via `vpunpcklqdq` / `vpunpckhqdq`.
    #[inline(always)]
    pub(crate) unsafe fn aos_to_soa_128(v0: __m512i, v1: __m512i) -> Soa512 {
        unsafe { (_mm512_unpacklo_epi64(v0, v1), _mm512_unpackhi_epi64(v0, v1)) }
    }

    #[inline(always)]
    pub(crate) unsafe fn soa_to_aos_128(s: Soa512) -> (__m512i, __m512i) {
        unsafe {
            (
                _mm512_unpacklo_epi64(s.0, s.1),
                _mm512_unpackhi_epi64(s.0, s.1),
            )
        }
    }

    /// 64-bit AoS -> SoA: 1-cycle in-lane `vshufps` (`0x88` / `0xdd`).
    #[inline(always)]
    pub(crate) unsafe fn aos_to_soa_64(v0: __m512i, v1: __m512i) -> Soa512 {
        unsafe {
            let f0 = _mm512_castsi512_ps(v0);
            let f1 = _mm512_castsi512_ps(v1);
            (
                _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(f0, f1)),
                _mm512_castps_si512(_mm512_shuffle_ps::<0xdd>(f0, f1)),
            )
        }
    }

    /// 64-bit SoA -> AoS: 1-cycle in-lane `vpunpckldq` / `vpunpckhdq`.
    #[inline(always)]
    pub(crate) unsafe fn soa_to_aos_64(s: Soa512) -> (__m512i, __m512i) {
        unsafe {
            (
                _mm512_unpacklo_epi32(s.0, s.1),
                _mm512_unpackhi_epi32(s.0, s.1),
            )
        }
    }

    /// 32-bit AoS <-> SoA using AVX-512BW `vpermt2w`.
    #[cfg(target_feature = "avx512bw")]
    #[inline(always)]
    pub(crate) unsafe fn aos_to_soa_32(v0: __m512i, v1: __m512i) -> Soa512 {
        const EVEN: [u16; 32] = {
            let mut a = [0; 32];
            let mut i = 0;
            while i < 32 {
                a[i] = (2 * i) as u16;
                i += 1;
            }
            a
        };
        const ODD: [u16; 32] = {
            let mut a = [0; 32];
            let mut i = 0;
            while i < 32 {
                a[i] = (2 * i + 1) as u16;
                i += 1;
            }
            a
        };
        unsafe {
            let ev = _mm512_loadu_si512(EVEN.as_ptr().cast());
            let od = _mm512_loadu_si512(ODD.as_ptr().cast());
            (
                _mm512_permutex2var_epi16(v0, ev, v1),
                _mm512_permutex2var_epi16(v0, od, v1),
            )
        }
    }

    #[cfg(target_feature = "avx512bw")]
    #[inline(always)]
    pub(crate) unsafe fn soa_to_aos_32(s: Soa512) -> (__m512i, __m512i) {
        const LO: [u16; 32] = {
            let mut a = [0; 32];
            let mut i = 0;
            while i < 16 {
                a[2 * i] = i as u16;
                a[2 * i + 1] = (32 + i) as u16;
                i += 1;
            }
            a
        };
        const HI: [u16; 32] = {
            let mut a = [0; 32];
            let mut i = 0;
            while i < 16 {
                a[2 * i] = (16 + i) as u16;
                a[2 * i + 1] = (48 + i) as u16;
                i += 1;
            }
            a
        };
        unsafe {
            let lo = _mm512_loadu_si512(LO.as_ptr().cast());
            let hi = _mm512_loadu_si512(HI.as_ptr().cast());
            (
                _mm512_permutex2var_epi16(s.0, lo, s.1),
                _mm512_permutex2var_epi16(s.0, hi, s.1),
            )
        }
    }

    /// 16-bit AoS <-> SoA using AVX-512VBMI `vpermt2b` (or byte-unpack fallback).
    #[cfg(target_feature = "avx512vbmi")]
    #[inline(always)]
    pub(crate) unsafe fn aos_to_soa_16(v0: __m512i, v1: __m512i) -> Soa512 {
        const EVEN: [u8; 64] = {
            let mut a = [0; 64];
            let mut i = 0;
            while i < 64 {
                a[i] = (2 * i) as u8;
                i += 1;
            }
            a
        };
        const ODD: [u8; 64] = {
            let mut a = [0; 64];
            let mut i = 0;
            while i < 64 {
                a[i] = (2 * i + 1) as u8;
                i += 1;
            }
            a
        };
        unsafe {
            let ev = _mm512_loadu_si512(EVEN.as_ptr().cast());
            let od = _mm512_loadu_si512(ODD.as_ptr().cast());
            (
                _mm512_permutex2var_epi8(v0, ev, v1),
                _mm512_permutex2var_epi8(v0, od, v1),
            )
        }
    }

    #[cfg(target_feature = "avx512vbmi")]
    #[inline(always)]
    pub(crate) unsafe fn soa_to_aos_16(s: Soa512) -> (__m512i, __m512i) {
        const LO: [u8; 64] = {
            let mut a = [0; 64];
            let mut i = 0;
            while i < 32 {
                a[2 * i] = i as u8;
                a[2 * i + 1] = (64 + i) as u8;
                i += 1;
            }
            a
        };
        const HI: [u8; 64] = {
            let mut a = [0; 64];
            let mut i = 0;
            while i < 32 {
                a[2 * i] = (32 + i) as u8;
                a[2 * i + 1] = (96 + i) as u8;
                i += 1;
            }
            a
        };
        unsafe {
            let lo = _mm512_loadu_si512(LO.as_ptr().cast());
            let hi = _mm512_loadu_si512(HI.as_ptr().cast());
            (
                _mm512_permutex2var_epi8(s.0, lo, s.1),
                _mm512_permutex2var_epi8(s.0, hi, s.1),
            )
        }
    }
}

// ============================================================================
// AVX-512 GFNI + VBMI 64-Element Batch Embedding Kernels
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi"
))]
pub(crate) mod gfni_embed {
    use core::arch::x86_64::*;

    /// Transpose 16 byte-plane ZMMs (where byte `16*lane + q` of `r[o]` is byte `o` of element
    /// `4*q + lane`) directly into 16 sequential AoS ZMMs (`dst[0..64]` as `16`-byte elements).
    #[inline(always)]
    pub(crate) unsafe fn store_16_planes(mut r: [__m512i; 16], dst: *mut u8) {
        unsafe {
            // Stage 0: 8-bit interleave within each 128-bit lane
            let mut s0 = [_mm512_setzero_si512(); 16];
            for i in 0..8 {
                s0[2 * i] = _mm512_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
                s0[2 * i + 1] = _mm512_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
            }
            // Stage 1: 16-bit interleave
            let mut s1 = [_mm512_setzero_si512(); 16];
            for g in 0..4 {
                let b = 4 * g;
                s1[b] = _mm512_unpacklo_epi16(s0[b], s0[b + 2]);
                s1[b + 1] = _mm512_unpackhi_epi16(s0[b], s0[b + 2]);
                s1[b + 2] = _mm512_unpacklo_epi16(s0[b + 1], s0[b + 3]);
                s1[b + 3] = _mm512_unpackhi_epi16(s0[b + 1], s0[b + 3]);
            }
            // Stage 2: 32-bit interleave
            let mut s2 = [_mm512_setzero_si512(); 16];
            for g in 0..2 {
                let b = 8 * g;
                for j in 0..4 {
                    s2[b + 2 * j] = _mm512_unpacklo_epi32(s1[b + j], s1[b + j + 4]);
                    s2[b + 2 * j + 1] = _mm512_unpackhi_epi32(s1[b + j], s1[b + j + 4]);
                }
            }
            // Stage 3: 64-bit interleave -> each 128-bit lane holds a complete 16-byte element!
            // `r[2*j]` has q = 2*j_hi + ... specifically `q = 2*j`? Let's trace exact q order:
            // After stage 0: index bit 0 selects q bit 3 (0..8 vs 8..16).
            // After stage 1: index bit 1 selects q bit 3, index bit 0 selects q bit 2.
            // After stage 2: index bits (2,1,0) select q bits (3,2,1).
            // After stage 3: index `2*j` has q bits (3,2,1,0) = `2*j`, wait:
            // s1[0]: q=0..4, s1[1]: q=4..8, s1[2]: q=8..12, s1[3]: q=12..16!
            // s2[0]: q=0..2, s2[1]: q=2..4, s2[2]: q=4..6, s2[3]: q=6..8, ..., s2[7]: q=14..16!
            // r[2*j] = unpacklo_epi64(s2[j], s2[j+8]) -> q = 2*j!
            // r[2*j+1] = unpackhi_epi64(s2[j], s2[j+8]) -> q = 2*j + 1!
            // They are ALREADY IN EXACT SEQUENTIAL ORDER q = 0..16!
            for j in 0..8 {
                r[2 * j] = _mm512_unpacklo_epi64(s2[j], s2[j + 8]);
                r[2 * j + 1] = _mm512_unpackhi_epi64(s2[j], s2[j + 8]);
            }
            for (q, reg) in r.into_iter().enumerate() {
                _mm512_storeu_si512(dst.add(q * 64).cast(), reg);
            }
        }
    }

    /// Transpose 8 byte-plane ZMMs (where byte `8*lane + q` of `r[o]` is byte `o` of element
    /// `8*q + lane`, `lane in 0..8, q in 0..8`) into 8 sequential AoS ZMMs (`dst[0..64]` as 8-byte elements).
    #[inline(always)]
    pub(crate) unsafe fn store_8_planes(mut r: [__m512i; 8], dst: *mut u8) {
        unsafe {
            // Stage 0 (8-bit): inside each 128-bit lane (16 bytes = 2 qwords),
            // unpacklo takes bytes 0..8 (qword 0, i.e., even lane = 2*k)
            // unpackhi takes bytes 8..16 (qword 1, i.e., odd lane = 2*k+1)!
            // Wait: we want q-order! Each 128-bit lane has 2 qwords (bytes 0..8 and 8..16).
            // So `r[o]` byte `16*half + 8*sub + q` (half in 0..4, sub in 0..2, q in 0..8):
            // After 3 stages (epi8, epi16, epi32), each 64-bit qword in output is ONE 8-byte element!
            // Specifically:
            //   s0[2*i]   = unpacklo_epi8(r[2*i], r[2*i+1])   -> bytes 0..8 of each 128b lane (sub=0, q=0..8)
            //   s0[2*i+1] = unpackhi_epi8(r[2*i], r[2*i+1])   -> bytes 8..16 of each 128b lane (sub=1, q=0..8)
            //   s1[0] = unpacklo_epi16(s0[0], s0[2])          -> sub=0, q=0..4
            //   s1[1] = unpackhi_epi16(s0[0], s0[2])          -> sub=0, q=4..8
            //   s1[2] = unpacklo_epi16(s0[1], s0[3])          -> sub=1, q=0..4
            //   s1[3] = unpackhi_epi16(s0[1], s0[3])          -> sub=1, q=4..8
            //   s2[0] = unpacklo_epi32(s1[0], s1[4]) -> q=0,1 (sub=0 in both qwords of each 128b lane!)
            // Wait: s2[2*j] has q=2*j in qword 0 and q=2*j+1 in qword 1 of each 128b lane!
            // That's element ordering: `dst[out_zmm]` has 8 qwords = `[(half=0,q0), (half=0,q1), (half=1,q0)...]`
            // So if we simply make `elem(half, sub, q) = 8 * (4*sub + q/2) + (2*half + q%2)`? Even simpler:
            // Let `byte pos` of input map DIRECTLY to the exact `(half, sub, q)` slot!
            // Let's check exact slot of output `(out_reg, out_qword)`:
            //   out_reg = 2*j + k  where j in 0..4 (j = 2*sub + q_hi2), k in 0..2 (q_mid = k):
            //   Actually: let's just trace the exact output element at `(reg_idx, qword_idx)`!
            //   s0[2*i]   has sub=0 (q=0..8);  s0[2*i+1] has sub=1 (q=0..8)
            //   s1[0]     has sub=0, q=0..4;   s1[1]     has sub=0, q=4..8
            //   s1[2]     has sub=1, q=0..4;   s1[3]     has sub=1, q=4..8
            //   (and s1[4..8] same for bytes 4..8)
            //   r[2*j]    = unpacklo_epi32(s1[j], s1[j+4]) -> q = {0,1} (for j even) or {4,5} (for j odd)
            //   r[2*j+1]  = unpackhi_epi32(s1[j], s1[j+4]) -> q = {2,3} (for j even) or {6,7} (for j odd)
            // So in `r[out_reg]`, 128-bit lane `half in 0..4` has qword 0 = `(half, sub, q_even)` and
            // qword 1 = `(half, sub, q_even+1)` where `sub = out_reg / 4` and `q_even = 2 * (out_reg % 4)`!
            // Therefore `out_qword = 2 * half + (q & 1)` has `elem = 8 * out_reg + out_qword`
            //   = `8 * (4*sub + (q >> 1)) + 2*half + (q & 1)`!
            let mut s0 = [_mm512_setzero_si512(); 8];
            for i in 0..4 {
                s0[2 * i] = _mm512_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
                s0[2 * i + 1] = _mm512_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
            }
            let mut s1 = [_mm512_setzero_si512(); 8];
            for g in 0..2 {
                let b = 4 * g;
                s1[b] = _mm512_unpacklo_epi16(s0[b], s0[b + 2]);
                s1[b + 1] = _mm512_unpackhi_epi16(s0[b], s0[b + 2]);
                s1[b + 2] = _mm512_unpacklo_epi16(s0[b + 1], s0[b + 3]);
                s1[b + 3] = _mm512_unpackhi_epi16(s0[b + 1], s0[b + 3]);
            }
            for j in 0..4 {
                r[2 * j] = _mm512_unpacklo_epi32(s1[j], s1[j + 4]);
                r[2 * j + 1] = _mm512_unpackhi_epi32(s1[j], s1[j + 4]);
            }
            for (idx, reg) in r.into_iter().enumerate() {
                _mm512_storeu_si512(dst.add(idx * 64).cast(), reg);
            }
        }
    }

    /// Build byte-gather index table for a 64-element batch from `IN_BYTES`-byte inputs into
    /// byte-plane layout matching `store_16_planes` (`elem(pos) = 4*(pos % 16) + (pos / 16)`).
    const fn elem_for_16(pos: usize) -> usize {
        4 * (pos % 16) + (pos / 16)
    }

    /// Build byte-gather index table matching `store_8_planes`.
    const fn elem_for_8(pos: usize) -> usize {
        let half = pos / 16;
        let sub = (pos % 16) / 8;
        let q = pos % 8;
        8 * (4 * sub + (q >> 1)) + 2 * half + (q & 1)
    }

    const fn gather_2_idx<const OUT: usize>(in_byte: usize) -> [u8; 64] {
        let mut idx = [0u8; 64];
        let mut pos = 0;
        while pos < 64 {
            let elem = if OUT == 16 {
                elem_for_16(pos)
            } else {
                elem_for_8(pos)
            };
            idx[pos] = (2 * elem + in_byte) as u8;
            pos += 1;
        }
        idx
    }

    const fn gather_4_idx_mask<const OUT: usize>(in_byte: usize, pair: usize) -> ([u8; 64], u64) {
        let mut idx = [0u8; 64];
        let mut mask = 0u64;
        let lo_elem = pair * 32;
        let hi_elem = lo_elem + 32;
        let mut pos = 0;
        while pos < 64 {
            let elem = if OUT == 16 {
                elem_for_16(pos)
            } else {
                elem_for_8(pos)
            };
            if elem >= lo_elem && elem < hi_elem {
                idx[pos] = (4 * (elem - lo_elem) + in_byte) as u8;
                mask |= 1u64 << pos;
            }
            pos += 1;
        }
        (idx, mask)
    }

    const fn gather_8_idx_mask<const OUT: usize>(in_byte: usize, pair: usize) -> ([u8; 64], u64) {
        let mut idx = [0u8; 64];
        let mut mask = 0u64;
        let lo_elem = pair * 16;
        let hi_elem = lo_elem + 16;
        let mut pos = 0;
        while pos < 64 {
            let elem = if OUT == 16 {
                elem_for_16(pos)
            } else {
                elem_for_8(pos)
            };
            if elem >= lo_elem && elem < hi_elem {
                idx[pos] = (8 * (elem - lo_elem) + in_byte) as u8;
                mask |= 1u64 << pos;
            }
            pos += 1;
        }
        (idx, mask)
    }

    #[inline(always)]
    unsafe fn apply_gfni_2<const OUT: usize>(
        b: [__m512i; 2],
        gfni: &[[u64; 2]; OUT],
    ) -> [__m512i; OUT] {
        unsafe {
            core::array::from_fn(|o| {
                let t0 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[0], _mm512_set1_epi64(gfni[o][0] as i64));
                let t1 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[1], _mm512_set1_epi64(gfni[o][1] as i64));
                _mm512_xor_si512(t0, t1)
            })
        }
    }

    #[inline(always)]
    unsafe fn apply_gfni_4<const OUT: usize>(
        b: [__m512i; 4],
        gfni: &[[u64; 4]; OUT],
    ) -> [__m512i; OUT] {
        unsafe {
            core::array::from_fn(|o| {
                let t0 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[0], _mm512_set1_epi64(gfni[o][0] as i64));
                let t1 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[1], _mm512_set1_epi64(gfni[o][1] as i64));
                let t2 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[2], _mm512_set1_epi64(gfni[o][2] as i64));
                let t3 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[3], _mm512_set1_epi64(gfni[o][3] as i64));
                _mm512_xor_si512(_mm512_ternarylogic_epi64::<0x96>(t0, t1, t2), t3)
            })
        }
    }

    #[inline(always)]
    unsafe fn apply_gfni_8<const OUT: usize>(
        b: [__m512i; 8],
        gfni: &[[u64; 8]; OUT],
    ) -> [__m512i; OUT] {
        unsafe {
            core::array::from_fn(|o| {
                let t0 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[0], _mm512_set1_epi64(gfni[o][0] as i64));
                let t1 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[1], _mm512_set1_epi64(gfni[o][1] as i64));
                let t2 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[2], _mm512_set1_epi64(gfni[o][2] as i64));
                let t3 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[3], _mm512_set1_epi64(gfni[o][3] as i64));
                let t4 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[4], _mm512_set1_epi64(gfni[o][4] as i64));
                let t5 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[5], _mm512_set1_epi64(gfni[o][5] as i64));
                let t6 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[6], _mm512_set1_epi64(gfni[o][6] as i64));
                let t7 =
                    _mm512_gf2p8affine_epi64_epi8::<0>(b[7], _mm512_set1_epi64(gfni[o][7] as i64));
                let a = _mm512_ternarylogic_epi64::<0x96>(t0, t1, t2);
                let c = _mm512_ternarylogic_epi64::<0x96>(t3, t4, t5);
                let d = _mm512_xor_si512(t6, t7);
                _mm512_ternarylogic_epi64::<0x96>(a, c, d)
            })
        }
    }

    /// Embed 64 `F4Poly16` -> 64 `F4Poly128` using 32 `vgf2p8affineqb` (0.5/elem).
    #[inline]
    pub(crate) unsafe fn embed_64_16_to_128(src: *const u8, dst: *mut u8, gfni: &[[u64; 2]; 16]) {
        const IDX0: [u8; 64] = gather_2_idx::<16>(0);
        const IDX1: [u8; 64] = gather_2_idx::<16>(1);
        unsafe {
            let s0 = _mm512_loadu_si512(src.cast());
            let s1 = _mm512_loadu_si512(src.add(64).cast());
            let b0 = _mm512_permutex2var_epi8(s0, _mm512_loadu_si512(IDX0.as_ptr().cast()), s1);
            let b1 = _mm512_permutex2var_epi8(s0, _mm512_loadu_si512(IDX1.as_ptr().cast()), s1);
            store_16_planes(apply_gfni_2([b0, b1], gfni), dst);
        }
    }

    /// Embed 64 `F4Poly32` -> 64 `F4Poly128` using 64 `vgf2p8affineqb` (1.0/elem).
    #[inline]
    pub(crate) unsafe fn embed_64_32_to_128(src: *const u8, dst: *mut u8, gfni: &[[u64; 4]; 16]) {
        const P0: [([u8; 64], u64); 4] = [
            gather_4_idx_mask::<16>(0, 0),
            gather_4_idx_mask::<16>(1, 0),
            gather_4_idx_mask::<16>(2, 0),
            gather_4_idx_mask::<16>(3, 0),
        ];
        const P1: [([u8; 64], u64); 4] = [
            gather_4_idx_mask::<16>(0, 1),
            gather_4_idx_mask::<16>(1, 1),
            gather_4_idx_mask::<16>(2, 1),
            gather_4_idx_mask::<16>(3, 1),
        ];
        unsafe {
            let s0 = _mm512_loadu_si512(src.cast());
            let s1 = _mm512_loadu_si512(src.add(64).cast());
            let s2 = _mm512_loadu_si512(src.add(128).cast());
            let s3 = _mm512_loadu_si512(src.add(192).cast());
            let b: [__m512i; 4] = core::array::from_fn(|k| {
                let lo = _mm512_maskz_permutex2var_epi8(
                    P0[k].1,
                    s0,
                    _mm512_loadu_si512(P0[k].0.as_ptr().cast()),
                    s1,
                );
                let hi = _mm512_maskz_permutex2var_epi8(
                    P1[k].1,
                    s2,
                    _mm512_loadu_si512(P1[k].0.as_ptr().cast()),
                    s3,
                );
                _mm512_xor_si512(lo, hi)
            });
            store_16_planes(apply_gfni_4(b, gfni), dst);
        }
    }

    /// Embed 64 `F4Poly64` -> 64 `F4Poly128` using 128 `vgf2p8affineqb` (2.0/elem).
    #[inline]
    pub(crate) unsafe fn embed_64_64_to_128(src: *const u8, dst: *mut u8, gfni: &[[u64; 8]; 16]) {
        const P: [[([u8; 64], u64); 4]; 8] = {
            let mut tbl = [[([0u8; 64], 0u64); 4]; 8];
            let mut k = 0;
            while k < 8 {
                let mut pair = 0;
                while pair < 4 {
                    tbl[k][pair] = gather_8_idx_mask::<16>(k, pair);
                    pair += 1;
                }
                k += 1;
            }
            tbl
        };
        unsafe {
            let s: [__m512i; 8] =
                core::array::from_fn(|i| _mm512_loadu_si512(src.add(i * 64).cast()));
            let b: [__m512i; 8] = core::array::from_fn(|k| {
                let p0 = _mm512_maskz_permutex2var_epi8(
                    P[k][0].1,
                    s[0],
                    _mm512_loadu_si512(P[k][0].0.as_ptr().cast()),
                    s[1],
                );
                let p1 = _mm512_maskz_permutex2var_epi8(
                    P[k][1].1,
                    s[2],
                    _mm512_loadu_si512(P[k][1].0.as_ptr().cast()),
                    s[3],
                );
                let p2 = _mm512_maskz_permutex2var_epi8(
                    P[k][2].1,
                    s[4],
                    _mm512_loadu_si512(P[k][2].0.as_ptr().cast()),
                    s[5],
                );
                let p3 = _mm512_maskz_permutex2var_epi8(
                    P[k][3].1,
                    s[6],
                    _mm512_loadu_si512(P[k][3].0.as_ptr().cast()),
                    s[7],
                );
                _mm512_xor_si512(_mm512_ternarylogic_epi64::<0x96>(p0, p1, p2), p3)
            });
            store_16_planes(apply_gfni_8(b, gfni), dst);
        }
    }

    /// Embed 64 `F4Poly16` -> 64 `F4Poly64` using 16 `vgf2p8affineqb` (0.25/elem).
    #[inline]
    pub(crate) unsafe fn embed_64_16_to_64(src: *const u8, dst: *mut u8, gfni: &[[u64; 2]; 8]) {
        const IDX0: [u8; 64] = gather_2_idx::<8>(0);
        const IDX1: [u8; 64] = gather_2_idx::<8>(1);
        unsafe {
            let s0 = _mm512_loadu_si512(src.cast());
            let s1 = _mm512_loadu_si512(src.add(64).cast());
            let b0 = _mm512_permutex2var_epi8(s0, _mm512_loadu_si512(IDX0.as_ptr().cast()), s1);
            let b1 = _mm512_permutex2var_epi8(s0, _mm512_loadu_si512(IDX1.as_ptr().cast()), s1);
            store_8_planes(apply_gfni_2([b0, b1], gfni), dst);
        }
    }

    /// Embed 64 `F4Poly32` -> 64 `F4Poly64` using 32 `vgf2p8affineqb` (0.5/elem).
    #[inline]
    pub(crate) unsafe fn embed_64_32_to_64(src: *const u8, dst: *mut u8, gfni: &[[u64; 4]; 8]) {
        const P0: [([u8; 64], u64); 4] = [
            gather_4_idx_mask::<8>(0, 0),
            gather_4_idx_mask::<8>(1, 0),
            gather_4_idx_mask::<8>(2, 0),
            gather_4_idx_mask::<8>(3, 0),
        ];
        const P1: [([u8; 64], u64); 4] = [
            gather_4_idx_mask::<8>(0, 1),
            gather_4_idx_mask::<8>(1, 1),
            gather_4_idx_mask::<8>(2, 1),
            gather_4_idx_mask::<8>(3, 1),
        ];
        unsafe {
            let s0 = _mm512_loadu_si512(src.cast());
            let s1 = _mm512_loadu_si512(src.add(64).cast());
            let s2 = _mm512_loadu_si512(src.add(128).cast());
            let s3 = _mm512_loadu_si512(src.add(192).cast());
            let b: [__m512i; 4] = core::array::from_fn(|k| {
                let lo = _mm512_maskz_permutex2var_epi8(
                    P0[k].1,
                    s0,
                    _mm512_loadu_si512(P0[k].0.as_ptr().cast()),
                    s1,
                );
                let hi = _mm512_maskz_permutex2var_epi8(
                    P1[k].1,
                    s2,
                    _mm512_loadu_si512(P1[k].0.as_ptr().cast()),
                    s3,
                );
                _mm512_xor_si512(lo, hi)
            });
            store_8_planes(apply_gfni_4(b, gfni), dst);
        }
    }
}

// ============================================================================
// Portable / dispatched slice scaling helpers
// ============================================================================

#[inline]
pub(crate) fn scale_slice_128(src: &[F4Poly128], dst: &mut [F4Poly128], mult: F4Poly128) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        avx512::scale_slice_128(src, dst, mult);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    {
        for (&s, d) in src.iter().zip(dst) {
            *d = s * mult;
        }
    }
}

#[inline]
pub(crate) fn scale_slice_128_inplace(values: &mut [F4Poly128], mult: F4Poly128) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        avx512::scale_slice_128_inplace(values, mult);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    {
        for v in values {
            *v *= mult;
        }
    }
}

#[inline]
pub(crate) fn scale_slice_64(src: &[F4Poly64], dst: &mut [F4Poly64], mult: F4Poly64) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        avx512::scale_slice_64(src, dst, mult);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    {
        for (&s, d) in src.iter().zip(dst) {
            *d = s * mult;
        }
    }
}

#[inline]
pub(crate) fn scale_slice_64_inplace(values: &mut [F4Poly64], mult: F4Poly64) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        avx512::scale_slice_64_inplace(values, mult);
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    {
        for v in values {
            *v *= mult;
        }
    }
}

#[inline]
pub(crate) fn scale_slice_32(src: &[F4Poly32], dst: &mut [F4Poly32], mult: F4Poly32) {
    for (&s, d) in src.iter().zip(dst) {
        *d = s * mult;
    }
}

#[inline]
pub(crate) fn scale_slice_16(src: &[F4Poly16], dst: &mut [F4Poly16], mult: F4Poly16) {
    for (&s, d) in src.iter().zip(dst) {
        *d = s * mult;
    }
}
