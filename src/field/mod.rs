//! Native split bit-plane GF(4)[X] binary fields: `F4Poly16`, `F4Poly32`, `F4Poly64`, `F4Poly128`.
//!
//! Each element is represented as `a(X) + ω·b(X)` with the constant plane `a` in the low half
//! and the `ω` plane `b` in the high half, modulo an irreducible quadrinomial of the form
//! `X^n + X^j + X^k + ω` (where `ω² + ω + 1 = 0`).
//!
//! This layout gives:
//! - 3 `VPCLMULQDQ` per 4 elements of `F4Poly128` + 0-CLMUL 1-pass bitwise reduction,
//! - 4 single-cycle bitwise ops per 8 elements (0.5 ops/elem) in SoA QA CRT butterflies,
//! - zero bit-plane shuffling (`PEXT/PDEP`) or tower basis conversions across the entire protocol,
//! - consistent transitive subfield embeddings `F4Poly16 ↪ F4Poly32 ↪ F4Poly64 ↪ F4Poly128`
//!   accelerated by AVX-512 GFNI (`vgf2p8affineqb`) and consistent Cantor bases for additive RS encoding.

use core::fmt;
use core::iter::{Product, Sum};
use core::mem::ManuallyDrop;
use core::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};
use core::slice;

use rand::Rng;

pub(crate) mod constants;
pub(crate) mod simd;

use constants::{
    CANTOR_BASIS_16, CANTOR_BASIS_32, CANTOR_BASIS_64, CANTOR_BASIS_128, EMBED_16_TO_32,
    EMBED_16_TO_64, EMBED_16_TO_128, EMBED_32_TO_64, EMBED_32_TO_128, EMBED_64_TO_128,
};

/// Common interface for Castor's native binary fields (`F4Poly16`, `F4Poly32`, `F4Poly64`, `F4Poly128`).
pub trait BinaryField:
    Copy
    + Clone
    + Default
    + Eq
    + PartialEq
    + fmt::Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Sum
    + Product
    + private::Sealed
{
    const ZERO: Self;
    const ONE: Self;
    /// Generator `ω` of `GF(4)` satisfying `ω² + ω + 1 = 0`.
    const OMEGA: Self;
    /// `ω² = ω + 1`.
    const OMEGA2: Self;
    const NUM_BYTES: usize;
    const LOG_BITS: usize;
    const BITS: usize;

    fn from_bool(b: bool) -> Self;
    fn from_u128_le(v: u128) -> Self;
    fn to_u128_le(self) -> u128;
    fn from_le_bytes_slice(bytes: &[u8]) -> Self;
    fn write_le_bytes(self, out: &mut [u8]);
    fn random(rng: &mut impl Rng) -> Self;

    /// Multiply by `ω ∈ GF(4)`: `(a, b) -> (b, a ^ b)`.
    fn mul_omega(self) -> Self;

    /// Field squaring.
    fn square(self) -> Self;

    /// Multiplicative inverse (returns `None` for zero).
    fn try_inverse(self) -> Option<Self>;

    /// `i`-th Cantor basis vector `v_i`, satisfying `v_0 = 1` and `v_i² + v_i = v_{i-1}`.
    fn cantor_basis(i: usize) -> Self;

    /// Additive NTT domain point `∑ bit_k(index) · v_k`.
    #[inline]
    fn domain_point(mut index: usize) -> Self {
        let mut acc = Self::ZERO;
        while index != 0 {
            let bit = index.trailing_zeros() as usize;
            acc += Self::cantor_basis(bit);
            index &= index - 1;
        }
        acc
    }

    /// Consecutive step deltas for walking `domain_point(2 * j)` in O(1) XOR per step.
    fn domain_point_steps(levels: usize) -> Vec<Self> {
        let mut step = Self::ZERO;
        (0..levels)
            .map(|level| {
                step += Self::cantor_basis(level + 1);
                step
            })
            .collect()
    }

    /// Scale a slice by a constant multiplier into `dst`.
    fn scale_slice(src: &[Self], dst: &mut [Self], mult: Self);

    /// Scale a slice in place by a constant multiplier.
    fn scale_slice_inplace(values: &mut [Self], mult: Self);

    /// Allocate a zeroed `Vec<Self>` using OS zero-page allocation.
    fn zero_vec(len: usize) -> Vec<Self>;

    /// Zero-copy little-endian byte view of a contiguous slice of field elements.
    #[inline]
    fn as_bytes(slice: &[Self]) -> &[u8] {
        const { assert!(cfg!(target_endian = "little")) };
        // SAFETY: All `F4Poly*` types are `#[repr(transparent)]` over unsigned integers with
        // no padding and every bit pattern canonical.
        unsafe { slice::from_raw_parts(slice.as_ptr().cast::<u8>(), size_of_val(slice)) }
    }

    /// Mutable zero-copy little-endian byte view.
    #[inline]
    fn as_bytes_mut(slice: &mut [Self]) -> &mut [u8] {
        const { assert!(cfg!(target_endian = "little")) };
        // SAFETY: Same transparent layout invariant as `as_bytes`.
        unsafe { slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), size_of_val(slice)) }
    }
}

/// Transitive `GF(4)`-linear field embedding from a subfield `Self` into an extension field `T`.
pub trait EmbedInto<T: BinaryField>: BinaryField {
    /// Embed a single element into `T`.
    fn embed(self) -> T;

    /// Batch-embed `src` into `dst` (using AVX-512 GFNI when available).
    fn embed_slice(src: &[Self], dst: &mut [T]);
}

mod private {
    pub trait Sealed {}
}

macro_rules! define_f4_field {
    (
        $(#[$meta:meta])*
        $name:ident, $repr:ty, $half_bits:literal, $bits:literal, $log_bits:literal,
        $cantor:ident, $mul_fn:path, $sq_fn:path, $scale_fn:path, $scale_in_fn:path
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
        #[repr(transparent)]
        pub struct $name(pub $repr);

        impl $name {
            pub const ZERO: Self = Self(0);
            pub const ONE: Self = Self(1);
            pub const OMEGA: Self = Self(1 << $half_bits);
            pub const OMEGA2: Self = Self(1 | (1 << $half_bits));
            pub const NUM_BYTES: usize = core::mem::size_of::<$repr>();
            pub const LOG_BITS: usize = $log_bits;
            pub const BITS: usize = $bits;

            #[inline(always)]
            pub const fn from_repr(raw: $repr) -> Self {
                Self(raw)
            }

            #[inline(always)]
            pub const fn to_repr(self) -> $repr {
                self.0
            }

            #[inline(always)]
            pub const fn from_le_bytes(bytes: [u8; core::mem::size_of::<$repr>()]) -> Self {
                Self(<$repr>::from_le_bytes(bytes))
            }

            #[inline(always)]
            pub const fn to_le_bytes(self) -> [u8; core::mem::size_of::<$repr>()] {
                self.0.to_le_bytes()
            }

            #[inline(always)]
            pub const fn mul_omega_const(self) -> Self {
                let hi = self.0 >> $half_bits;
                Self((self.0 << $half_bits) ^ hi ^ (hi << $half_bits))
            }

            /// Exponentiation via square-and-multiply.
            #[inline]
            pub fn pow_u128(mut self, mut exp: u128) -> Self {
                let mut res = Self::ONE;
                while exp != 0 {
                    if exp & 1 == 1 {
                        res *= self;
                    }
                    self = self.square();
                    exp >>= 1;
                }
                res
            }

            /// Multiplicative inverse using an optimal Itoh–Tsujii addition chain for `2^BITS - 2`.
            #[inline]
            pub fn try_inverse_impl(self) -> Option<Self> {
                if self.0 == 0 {
                    return None;
                }
                // Compute x^(2^(BITS-1) - 1) via repeated squaring tree, then square once.
                // BITS is a power of 2: 16, 32, 64, 128.
                // Let t_k = x^(2^(2^k) - 1): t_0 = x, t_{k+1} = t_k^(2^(2^k)) * t_k.
                // Then x^(2^(BITS-1) - 1) = product over k=0..LOG_BITS-1 of t_k^(2^(2^k - 1))?
                // Even simpler: compute x^(2^m - 1) for m = BITS - 1 using binary decomposition
                // of m = (1 << LOG_BITS) - 1 = 1 + 2 + 4 + ... + 2^(LOG_BITS-1)!
                // Wait: 2^(a+b) - 1 = (2^a - 1) * 2^b + (2^b - 1), so starting from t_0 = x:
                let mut acc = self; // x^(2^1 - 1)
                let mut cur = self; // x^(2^(2^k) - 1)
                let mut k = 0;
                while k + 1 < $log_bits {
                    // cur_next = cur^(2^(2^k)) * cur = x^(2^(2^(k+1)) - 1)
                    let mut shifted = cur;
                    for _ in 0..(1usize << k) {
                        shifted = shifted.square();
                    }
                    cur = shifted * cur;
                    if k + 2 == $log_bits {
                        // We need m = BITS - 1 = (BITS/2) + (BITS/2 - 1),
                        // actually BITS - 1 = sum_{i=0}^{LOG_BITS-1} 2^i!
                        // Wait: acc currently holds x^(2^(2^(k+1) - 1) - 1)!
                    }
                    // Shift acc by 2^(k+1) squarings and multiply by cur!
                    for _ in 0..(1usize << (k + 1)) {
                        acc = acc.square();
                    }
                    acc *= cur;
                    k += 1;
                }
                // After loop: exponent of `acc` is:
                // k=0: start m=1; cur -> 2^2-1=3; acc -> (1<<2) + 3 = 7 (2^3-1)
                // k=1: cur -> 2^4-1=15; acc -> (7<<4) + 15 = 127 (2^7-1)
                // k=2: cur -> 2^8-1; acc -> 2^15 - 1 (for BITS=16, LOG_BITS=4!)
                // Wait: for LOG_BITS=4, loop runs k=0,1,2 -> acc = x^(2^15 - 1)!
                // Square once -> x^(2^16 - 2) = x^(-1)!
                // Let's verify for LOG_BITS=7 (BITS=128):
                // k=0 -> 2^3-1; k=1 -> 2^7-1; k=2 -> 2^15-1; k=3 -> 2^31-1; k=4 -> 2^63-1; k=5 -> 2^127-1!
                // Square once -> 2^128 - 2! Exact!
                Some(acc.square())
            }
        }

        impl private::Sealed for $name {}

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:#x})"), self.0)
            }
        }

        impl Add for $name {
            type Output = Self;
            #[inline(always)]
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 ^ rhs.0)
            }
        }

        impl AddAssign for $name {
            #[inline(always)]
            #[allow(clippy::suspicious_op_assign_impl)]
            fn add_assign(&mut self, rhs: Self) {
                self.0 ^= rhs.0;
            }
        }

        impl Sub for $name {
            type Output = Self;
            #[inline(always)]
            #[allow(clippy::suspicious_arithmetic_impl)]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 ^ rhs.0)
            }
        }

        impl SubAssign for $name {
            #[inline(always)]
            #[allow(clippy::suspicious_op_assign_impl)]
            fn sub_assign(&mut self, rhs: Self) {
                self.0 ^= rhs.0;
            }
        }

        impl Mul for $name {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self($mul_fn(self.0, rhs.0))
            }
        }

        impl MulAssign for $name {
            #[inline(always)]
            fn mul_assign(&mut self, rhs: Self) {
                self.0 = $mul_fn(self.0, rhs.0);
            }
        }

        impl Sum for $name {
            #[inline]
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ZERO, |a, b| a + b)
            }
        }

        impl<'a> Sum<&'a Self> for $name {
            #[inline]
            fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
                iter.fold(Self::ZERO, |a, &b| a + b)
            }
        }

        impl Product for $name {
            #[inline]
            fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ONE, |a, b| a * b)
            }
        }

        impl BinaryField for $name {
            const ZERO: Self = Self::ZERO;
            const ONE: Self = Self::ONE;
            const OMEGA: Self = Self::OMEGA;
            const OMEGA2: Self = Self::OMEGA2;
            const NUM_BYTES: usize = Self::NUM_BYTES;
            const LOG_BITS: usize = Self::LOG_BITS;
            const BITS: usize = Self::BITS;

            #[inline(always)]
            fn from_bool(b: bool) -> Self {
                Self(<$repr>::from(b))
            }

            #[inline(always)]
            fn from_u128_le(v: u128) -> Self {
                Self(v as $repr)
            }

            #[inline(always)]
            fn to_u128_le(self) -> u128 {
                u128::from(self.0)
            }

            #[inline(always)]
            fn from_le_bytes_slice(bytes: &[u8]) -> Self {
                Self(<$repr>::from_le_bytes(
                    bytes[..Self::NUM_BYTES].try_into().unwrap(),
                ))
            }

            #[inline(always)]
            fn write_le_bytes(self, out: &mut [u8]) {
                out[..Self::NUM_BYTES].copy_from_slice(&self.0.to_le_bytes());
            }

            #[inline]
            fn random(rng: &mut impl Rng) -> Self {
                let mut buf = [0u8; core::mem::size_of::<$repr>()];
                rng.fill_bytes(&mut buf);
                Self::from_le_bytes(buf)
            }

            #[inline(always)]
            fn mul_omega(self) -> Self {
                self.mul_omega_const()
            }

            #[inline(always)]
            fn square(self) -> Self {
                Self($sq_fn(self.0))
            }

            #[inline]
            fn try_inverse(self) -> Option<Self> {
                self.try_inverse_impl()
            }

            #[inline(always)]
            fn cantor_basis(i: usize) -> Self {
                Self($cantor[i])
            }

            #[inline]
            fn scale_slice(src: &[Self], dst: &mut [Self], mult: Self) {
                $scale_fn(src, dst, mult);
            }

            #[inline]
            fn scale_slice_inplace(values: &mut [Self], mult: Self) {
                $scale_in_fn(values, mult);
            }

            #[inline]
            fn zero_vec(len: usize) -> Vec<Self> {
                let mut raw = ManuallyDrop::new(vec![0 as $repr; len]);
                // SAFETY: `#[repr(transparent)]` over `$repr` with zero canonical.
                unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast(), raw.len(), raw.capacity()) }
            }
        }
    };
}

fn scale_slice_32_inplace(values: &mut [F4Poly32], mult: F4Poly32) {
    for v in values {
        *v *= mult;
    }
}

fn scale_slice_16_inplace(values: &mut [F4Poly16], mult: F4Poly16) {
    for v in values {
        *v *= mult;
    }
}

define_f4_field!(
    /// `GF(2^16) = GF(4)[W] / (W^8 + W^3 + W + ω)` in split bit-plane layout `(a: u8, b: u8)`.
    F4Poly16, u16, 8, 16, 4,
    CANTOR_BASIS_16, simd::mul_16_scalar, simd::square_16_scalar, simd::scale_slice_16, scale_slice_16_inplace
);
define_f4_field!(
    /// `GF(2^32) = GF(4)[Z] / (Z^16 + Z^3 + Z + ω)` in split bit-plane layout `(a: u16, b: u16)`.
    F4Poly32, u32, 16, 32, 5,
    CANTOR_BASIS_32, simd::mul_32_scalar, simd::square_32_scalar, simd::scale_slice_32, scale_slice_32_inplace
);
define_f4_field!(
    /// `GF(2^64) = GF(4)[Y] / (Y^32 + Y^3 + Y + ω)` in split bit-plane layout `(a: u32, b: u32)`.
    F4Poly64, u64, 32, 64, 6,
    CANTOR_BASIS_64, simd::mul_64_scalar, simd::square_64_scalar, simd::scale_slice_64, simd::scale_slice_64_inplace
);
define_f4_field!(
    /// `GF(2^128) = GF(4)[X] / (X^64 + X^21 + X^2 + ω)` in split bit-plane layout `(a: u64, b: u64)`.
    F4Poly128, u128, 64, 128, 7,
    CANTOR_BASIS_128, simd::mul_128_scalar, simd::square_128_scalar, simd::scale_slice_128, simd::scale_slice_128_inplace
);

// ============================================================================
// Identity and Subfield Embeddings (`EmbedInto`)
// ============================================================================

impl<F: BinaryField> EmbedInto<F> for F {
    #[inline(always)]
    fn embed(self) -> F {
        self
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F]) {
        dst.copy_from_slice(src);
    }
}

#[inline(always)]
fn embed_scalar_2<T: BinaryField>(v: u16, table: &[[T; 256]; 2]) -> T {
    let [b0, b1] = v.to_le_bytes();
    table[0][usize::from(b0)] + table[1][usize::from(b1)]
}

#[inline(always)]
fn embed_scalar_4<T: BinaryField>(v: u32, table: &[[T; 256]; 4]) -> T {
    let [b0, b1, b2, b3] = v.to_le_bytes();
    (table[0][usize::from(b0)] + table[1][usize::from(b1)])
        + (table[2][usize::from(b2)] + table[3][usize::from(b3)])
}

#[inline(always)]
fn embed_scalar_8<T: BinaryField>(v: u64, table: &[[T; 256]; 8]) -> T {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    ((table[0][usize::from(b0)] + table[1][usize::from(b1)])
        + (table[2][usize::from(b2)] + table[3][usize::from(b3)]))
        + ((table[4][usize::from(b4)] + table[5][usize::from(b5)])
            + (table[6][usize::from(b6)] + table[7][usize::from(b7)]))
}

impl EmbedInto<F4Poly32> for F4Poly16 {
    #[inline(always)]
    fn embed(self) -> F4Poly32 {
        embed_scalar_2(self.0, &EMBED_16_TO_32.bytes)
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F4Poly32]) {
        assert_eq!(src.len(), dst.len());
        let table = &EMBED_16_TO_32.bytes;
        for (&s, d) in src.iter().zip(dst) {
            *d = embed_scalar_2(s.0, table);
        }
    }
}

impl EmbedInto<F4Poly64> for F4Poly16 {
    #[inline(always)]
    fn embed(self) -> F4Poly64 {
        embed_scalar_2(self.0, &EMBED_16_TO_64.bytes)
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F4Poly64]) {
        assert_eq!(src.len(), dst.len());
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "gfni",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))]
        let (src, dst) = {
            let gfni = &EMBED_16_TO_64.gfni;
            let (s_chunks, s_tail) = src.as_chunks::<64>();
            let (d_chunks, d_tail) = dst.as_chunks_mut::<64>();
            for (s, d) in s_chunks.iter().zip(d_chunks) {
                unsafe {
                    simd::gfni_embed::embed_64_16_to_64(
                        s.as_ptr().cast(),
                        d.as_mut_ptr().cast(),
                        gfni,
                    );
                }
            }
            (s_tail, d_tail)
        };
        let table = &EMBED_16_TO_64.bytes;
        for (&s, d) in src.iter().zip(dst) {
            *d = embed_scalar_2(s.0, table);
        }
    }
}

impl EmbedInto<F4Poly128> for F4Poly16 {
    #[inline(always)]
    fn embed(self) -> F4Poly128 {
        embed_scalar_2(self.0, &EMBED_16_TO_128.bytes)
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F4Poly128]) {
        assert_eq!(src.len(), dst.len());
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "gfni",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))]
        let (src, dst) = {
            let gfni = &EMBED_16_TO_128.gfni;
            let (s_chunks, s_tail) = src.as_chunks::<64>();
            let (d_chunks, d_tail) = dst.as_chunks_mut::<64>();
            for (s, d) in s_chunks.iter().zip(d_chunks) {
                unsafe {
                    simd::gfni_embed::embed_64_16_to_128(
                        s.as_ptr().cast(),
                        d.as_mut_ptr().cast(),
                        gfni,
                    );
                }
            }
            (s_tail, d_tail)
        };
        let table = &EMBED_16_TO_128.bytes;
        for (&s, d) in src.iter().zip(dst) {
            *d = embed_scalar_2(s.0, table);
        }
    }
}

impl EmbedInto<F4Poly64> for F4Poly32 {
    #[inline(always)]
    fn embed(self) -> F4Poly64 {
        embed_scalar_4(self.0, &EMBED_32_TO_64.bytes)
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F4Poly64]) {
        assert_eq!(src.len(), dst.len());
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "gfni",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))]
        let (src, dst) = {
            let gfni = &EMBED_32_TO_64.gfni;
            let (s_chunks, s_tail) = src.as_chunks::<64>();
            let (d_chunks, d_tail) = dst.as_chunks_mut::<64>();
            for (s, d) in s_chunks.iter().zip(d_chunks) {
                unsafe {
                    simd::gfni_embed::embed_64_32_to_64(
                        s.as_ptr().cast(),
                        d.as_mut_ptr().cast(),
                        gfni,
                    );
                }
            }
            (s_tail, d_tail)
        };
        let table = &EMBED_32_TO_64.bytes;
        for (&s, d) in src.iter().zip(dst) {
            *d = embed_scalar_4(s.0, table);
        }
    }
}

impl EmbedInto<F4Poly128> for F4Poly32 {
    #[inline(always)]
    fn embed(self) -> F4Poly128 {
        embed_scalar_4(self.0, &EMBED_32_TO_128.bytes)
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F4Poly128]) {
        assert_eq!(src.len(), dst.len());
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "gfni",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))]
        let (src, dst) = {
            let gfni = &EMBED_32_TO_128.gfni;
            let (s_chunks, s_tail) = src.as_chunks::<64>();
            let (d_chunks, d_tail) = dst.as_chunks_mut::<64>();
            for (s, d) in s_chunks.iter().zip(d_chunks) {
                unsafe {
                    simd::gfni_embed::embed_64_32_to_128(
                        s.as_ptr().cast(),
                        d.as_mut_ptr().cast(),
                        gfni,
                    );
                }
            }
            (s_tail, d_tail)
        };
        let table = &EMBED_32_TO_128.bytes;
        for (&s, d) in src.iter().zip(dst) {
            *d = embed_scalar_4(s.0, table);
        }
    }
}

impl EmbedInto<F4Poly128> for F4Poly64 {
    #[inline(always)]
    fn embed(self) -> F4Poly128 {
        embed_scalar_8(self.0, &EMBED_64_TO_128.bytes)
    }

    #[inline]
    fn embed_slice(src: &[Self], dst: &mut [F4Poly128]) {
        assert_eq!(src.len(), dst.len());
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "gfni",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vbmi"
        ))]
        let (src, dst) = {
            let gfni = &EMBED_64_TO_128.gfni;
            let (s_chunks, s_tail) = src.as_chunks::<64>();
            let (d_chunks, d_tail) = dst.as_chunks_mut::<64>();
            for (s, d) in s_chunks.iter().zip(d_chunks) {
                unsafe {
                    simd::gfni_embed::embed_64_64_to_128(
                        s.as_ptr().cast(),
                        d.as_mut_ptr().cast(),
                        gfni,
                    );
                }
            }
            (s_tail, d_tail)
        };
        let table = &EMBED_64_TO_128.bytes;
        for (&s, d) in src.iter().zip(dst) {
            *d = embed_scalar_8(s.0, table);
        }
    }
}

impl From<F4Poly16> for F4Poly32 {
    #[inline(always)]
    fn from(x: F4Poly16) -> Self {
        x.embed()
    }
}

impl From<F4Poly16> for F4Poly64 {
    #[inline(always)]
    fn from(x: F4Poly16) -> Self {
        x.embed()
    }
}

impl From<F4Poly16> for F4Poly128 {
    #[inline(always)]
    fn from(x: F4Poly16) -> Self {
        x.embed()
    }
}

impl From<F4Poly32> for F4Poly64 {
    #[inline(always)]
    fn from(x: F4Poly32) -> Self {
        x.embed()
    }
}

impl From<F4Poly32> for F4Poly128 {
    #[inline(always)]
    fn from(x: F4Poly32) -> Self {
        x.embed()
    }
}

impl From<F4Poly64> for F4Poly128 {
    #[inline(always)]
    fn from(x: F4Poly64) -> Self {
        x.embed()
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn test_field_axioms<F: BinaryField>() {
        let mut rng = StdRng::seed_from_u64(42 + F::BITS as u64);
        assert_eq!(F::OMEGA.square() + F::OMEGA + F::ONE, F::ZERO);
        assert_eq!(F::OMEGA2, F::OMEGA + F::ONE);
        assert_eq!(F::ZERO.try_inverse(), None);
        assert_eq!(F::ONE.try_inverse(), Some(F::ONE));

        // Cantor basis checks
        assert_eq!(F::cantor_basis(0), F::ONE);
        assert_eq!(F::cantor_basis(1), F::OMEGA);
        for i in 1..F::BITS {
            let v = F::cantor_basis(i);
            assert_eq!(v.square() + v, F::cantor_basis(i - 1), "Cantor v_{i}");
        }

        // Basis-bit exhaustive mul_omega & square checks
        for bit in 0..F::BITS {
            let e = F::from_u128_le(1u128 << bit);
            assert_eq!(e.mul_omega(), e * F::OMEGA);
            assert_eq!(e.square(), e * e);
            let inv = e.try_inverse().unwrap();
            assert_eq!(e * inv, F::ONE);
        }

        // Random field axioms
        for _ in 0..256 {
            let a = F::random(&mut rng);
            let b = F::random(&mut rng);
            let c = F::random(&mut rng);
            assert_eq!(a + a, F::ZERO);
            assert_eq!(a * b, b * a);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a.square(), a * a);
            assert_eq!(a.mul_omega(), a * F::OMEGA);
            if a != F::ZERO {
                assert_eq!(a * a.try_inverse().unwrap(), F::ONE);
            }
        }
    }

    #[test]
    fn all_four_fields_satisfy_axioms_and_cantor() {
        test_field_axioms::<F4Poly16>();
        test_field_axioms::<F4Poly32>();
        test_field_axioms::<F4Poly64>();
        test_field_axioms::<F4Poly128>();
    }

    fn test_embedding<S: EmbedInto<T>, T: BinaryField>() {
        let mut rng = StdRng::seed_from_u64(100 + S::BITS as u64 * 1000 + T::BITS as u64);
        assert_eq!(S::ZERO.embed(), T::ZERO);
        assert_eq!(S::ONE.embed(), T::ONE);
        assert_eq!(S::OMEGA.embed(), T::OMEGA);
        for i in 0..S::BITS {
            assert_eq!(S::cantor_basis(i).embed(), T::cantor_basis(i));
        }

        // Ring homomorphism
        for _ in 0..128 {
            let a = S::random(&mut rng);
            let b = S::random(&mut rng);
            assert_eq!((a + b).embed(), a.embed() + b.embed());
            assert_eq!((a * b).embed(), a.embed() * b.embed());
        }

        // Batch GFNI vs scalar on every single basis bit + random tail
        let mut src = Vec::with_capacity(192 + 13);
        for bit in 0..S::BITS {
            src.push(S::from_u128_le(1u128 << bit));
        }
        while src.len() < 192 + 13 {
            src.push(S::random(&mut rng));
        }
        let expected: Vec<T> = src.iter().map(|&x| x.embed()).collect();
        let mut actual = T::zero_vec(src.len());
        S::embed_slice(&src, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn all_embeddings_are_homomorphisms_and_transitive() {
        test_embedding::<F4Poly16, F4Poly32>();
        test_embedding::<F4Poly16, F4Poly64>();
        test_embedding::<F4Poly16, F4Poly128>();
        test_embedding::<F4Poly32, F4Poly64>();
        test_embedding::<F4Poly32, F4Poly128>();
        test_embedding::<F4Poly64, F4Poly128>();

        let mut rng = StdRng::seed_from_u64(999);
        for _ in 0..128 {
            let x = F4Poly16::random(&mut rng);
            let via_32_64: F4Poly128 = F4Poly64::from(F4Poly32::from(x)).into();
            let via_64: F4Poly128 = F4Poly64::from(x).into();
            let direct: F4Poly128 = x.into();
            assert_eq!(via_32_64, direct);
            assert_eq!(via_64, direct);
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    #[test]
    fn avx512_kernels_match_scalar() {
        use core::arch::x86_64::*;
        use simd::avx512;

        let mut rng = StdRng::seed_from_u64(777);
        let a128: Vec<_> = (0..37).map(|_| F4Poly128::random(&mut rng)).collect();
        let b128: Vec<_> = (0..37).map(|_| F4Poly128::random(&mut rng)).collect();
        let m128 = F4Poly128::random(&mut rng);

        // scale_slice_128
        let mut scaled = F4Poly128::zero_vec(a128.len());
        F4Poly128::scale_slice(&a128, &mut scaled, m128);
        for (&x, &y) in a128.iter().zip(&scaled) {
            assert_eq!(y, x * m128);
        }

        // square_128x4 & Acc128x4
        let mut expected_dot = F4Poly128::ZERO;
        unsafe {
            let mut acc = avx512::Acc128x4::zero();
            for (ac, bc) in a128.chunks_exact(4).zip(b128.chunks_exact(4)) {
                let va = avx512::load_128x4(ac.as_ptr());
                let vb = avx512::load_128x4(bc.as_ptr());
                let sq = avx512::square_128x4(va);
                let mut sq_out = [F4Poly128::ZERO; 4];
                avx512::store_128x4(sq_out.as_mut_ptr(), sq);
                for i in 0..4 {
                    assert_eq!(sq_out[i], ac[i].square());
                    expected_dot += ac[i] * bc[i];
                }
                acc.mac(va, vb);
            }
            assert_eq!(acc.reduce_horizontal(), expected_dot);
            let mut lane_sums = [F4Poly128::ZERO; 4];
            avx512::store_128x4(lane_sums.as_mut_ptr(), acc.reduce());
            assert_eq!(
                lane_sums[0] + lane_sums[1] + lane_sums[2] + lane_sums[3],
                expected_dot
            );
        }

        // scale_slice_64
        let a64: Vec<_> = (0..37).map(|_| F4Poly64::random(&mut rng)).collect();
        let m64 = F4Poly64::random(&mut rng);
        let mut scaled64 = F4Poly64::zero_vec(a64.len());
        F4Poly64::scale_slice(&a64, &mut scaled64, m64);
        for (&x, &y) in a64.iter().zip(&scaled64) {
            assert_eq!(y, x * m64);
        }

        // SoA AoS round-trip & butterflies for 128, 64, 32, 16
        unsafe {
            let x128: [F4Poly128; 8] = core::array::from_fn(|_| F4Poly128::random(&mut rng));
            let y128: [F4Poly128; 8] = core::array::from_fn(|_| F4Poly128::random(&mut rng));
            let mut sx = avx512::aos_to_soa_128(
                _mm512_loadu_si512(x128.as_ptr().cast()),
                _mm512_loadu_si512(x128[4..].as_ptr().cast()),
            );
            let mut sy = avx512::aos_to_soa_128(
                _mm512_loadu_si512(y128.as_ptr().cast()),
                _mm512_loadu_si512(y128[4..].as_ptr().cast()),
            );
            avx512::butterfly_t_soa(&mut sx, &mut sy);
            let (ox0, ox1) = avx512::soa_to_aos_128(sx);
            let (oy0, oy1) = avx512::soa_to_aos_128(sy);
            let mut got_x = [F4Poly128::ZERO; 8];
            let mut got_y = [F4Poly128::ZERO; 8];
            _mm512_storeu_si512(got_x.as_mut_ptr().cast(), ox0);
            _mm512_storeu_si512(got_x[4..].as_mut_ptr().cast(), ox1);
            _mm512_storeu_si512(got_y.as_mut_ptr().cast(), oy0);
            _mm512_storeu_si512(got_y[4..].as_mut_ptr().cast(), oy1);
            for i in 0..8 {
                let ex = x128[i] + y128[i].mul_omega();
                let ey = ex + y128[i];
                assert_eq!(got_x[i], ex);
                assert_eq!(got_y[i], ey);
            }
            avx512::butterfly_u_soa(&mut sx, &mut sy);
            let (rx0, rx1) = avx512::soa_to_aos_128(sx);
            let (ry0, ry1) = avx512::soa_to_aos_128(sy);
            _mm512_storeu_si512(got_x.as_mut_ptr().cast(), rx0);
            _mm512_storeu_si512(got_x[4..].as_mut_ptr().cast(), rx1);
            _mm512_storeu_si512(got_y.as_mut_ptr().cast(), ry0);
            _mm512_storeu_si512(got_y[4..].as_mut_ptr().cast(), ry1);
            assert_eq!(got_x, x128);
            assert_eq!(got_y, y128);

            // 64-bit SoA round-trip & butterfly
            let x64: [F4Poly64; 16] = core::array::from_fn(|_| F4Poly64::random(&mut rng));
            let y64: [F4Poly64; 16] = core::array::from_fn(|_| F4Poly64::random(&mut rng));
            let mut sx = avx512::aos_to_soa_64(
                _mm512_loadu_si512(x64.as_ptr().cast()),
                _mm512_loadu_si512(x64[8..].as_ptr().cast()),
            );
            let mut sy = avx512::aos_to_soa_64(
                _mm512_loadu_si512(y64.as_ptr().cast()),
                _mm512_loadu_si512(y64[8..].as_ptr().cast()),
            );
            avx512::butterfly_t_soa(&mut sx, &mut sy);
            let (ox0, ox1) = avx512::soa_to_aos_64(sx);
            let (oy0, oy1) = avx512::soa_to_aos_64(sy);
            let mut gx = [F4Poly64::ZERO; 16];
            let mut gy = [F4Poly64::ZERO; 16];
            _mm512_storeu_si512(gx.as_mut_ptr().cast(), ox0);
            _mm512_storeu_si512(gx[8..].as_mut_ptr().cast(), ox1);
            _mm512_storeu_si512(gy.as_mut_ptr().cast(), oy0);
            _mm512_storeu_si512(gy[8..].as_mut_ptr().cast(), oy1);
            for i in 0..16 {
                let ex = x64[i] + y64[i].mul_omega();
                assert_eq!(gx[i], ex);
                assert_eq!(gy[i], ex + y64[i]);
            }

            // 32-bit SoA round-trip & butterfly
            let x32: [F4Poly32; 32] = core::array::from_fn(|_| F4Poly32::random(&mut rng));
            let y32: [F4Poly32; 32] = core::array::from_fn(|_| F4Poly32::random(&mut rng));
            let mut sx = avx512::aos_to_soa_32(
                _mm512_loadu_si512(x32.as_ptr().cast()),
                _mm512_loadu_si512(x32[16..].as_ptr().cast()),
            );
            let mut sy = avx512::aos_to_soa_32(
                _mm512_loadu_si512(y32.as_ptr().cast()),
                _mm512_loadu_si512(y32[16..].as_ptr().cast()),
            );
            avx512::butterfly_t_soa(&mut sx, &mut sy);
            let (ox0, ox1) = avx512::soa_to_aos_32(sx);
            let (oy0, oy1) = avx512::soa_to_aos_32(sy);
            let mut gx = [F4Poly32::ZERO; 32];
            let mut gy = [F4Poly32::ZERO; 32];
            _mm512_storeu_si512(gx.as_mut_ptr().cast(), ox0);
            _mm512_storeu_si512(gx[16..].as_mut_ptr().cast(), ox1);
            _mm512_storeu_si512(gy.as_mut_ptr().cast(), oy0);
            _mm512_storeu_si512(gy[16..].as_mut_ptr().cast(), oy1);
            for i in 0..32 {
                let ex = x32[i] + y32[i].mul_omega();
                assert_eq!(gx[i], ex);
                assert_eq!(gy[i], ex + y32[i]);
            }

            // 16-bit SoA round-trip & butterfly
            #[cfg(target_feature = "avx512vbmi")]
            {
                let x16: [F4Poly16; 64] = core::array::from_fn(|_| F4Poly16::random(&mut rng));
                let y16: [F4Poly16; 64] = core::array::from_fn(|_| F4Poly16::random(&mut rng));
                let mut sx = avx512::aos_to_soa_16(
                    _mm512_loadu_si512(x16.as_ptr().cast()),
                    _mm512_loadu_si512(x16[32..].as_ptr().cast()),
                );
                let mut sy = avx512::aos_to_soa_16(
                    _mm512_loadu_si512(y16.as_ptr().cast()),
                    _mm512_loadu_si512(y16[32..].as_ptr().cast()),
                );
                avx512::butterfly_t_soa(&mut sx, &mut sy);
                let (ox0, ox1) = avx512::soa_to_aos_16(sx);
                let (oy0, oy1) = avx512::soa_to_aos_16(sy);
                let mut gx = [F4Poly16::ZERO; 64];
                let mut gy = [F4Poly16::ZERO; 64];
                _mm512_storeu_si512(gx.as_mut_ptr().cast(), ox0);
                _mm512_storeu_si512(gx[32..].as_mut_ptr().cast(), ox1);
                _mm512_storeu_si512(gy.as_mut_ptr().cast(), oy0);
                _mm512_storeu_si512(gy[32..].as_mut_ptr().cast(), oy1);
                for i in 0..64 {
                    let ex = x16[i] + y16[i].mul_omega();
                    assert_eq!(gx[i], ex);
                    assert_eq!(gy[i], ex + y16[i]);
                }
            }
        }
    }
}
