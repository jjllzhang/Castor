//! Binary extension field interface (`BinaryField`) and the paper's `Poly128` polynomial-basis
//! field `GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)` with embedded `F_4` subfield (§4 & §7.1).

use core::{
    fmt,
    iter::{Product, Sum},
    ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign},
    slice,
};

use rand::Rng;

pub mod poly128;

pub use poly128::Poly128;

/// Common interface for binary extension fields supporting `GF(4)` multiplication and Cantor bases.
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

    /// Multiply by `ω ∈ GF(4)`.
    #[must_use]
    fn mul_omega(self) -> Self;

    /// Field squaring.
    #[must_use]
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
        // SAFETY: `Poly128` is `#[repr(transparent)]` over `u128` with every bit pattern canonical.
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

mod private {
    pub trait Sealed {}
}
