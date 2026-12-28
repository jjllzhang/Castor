//! Non-tower polynomial-basis binary extension field `GF(2^128) = GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)`.
//!
//! Representation matches `succinctlabs/flock` (`flock_field::F128`) bit-for-bit: little-endian
//! 128-bit polynomial where bit `i` (`0..128`) is the coefficient of `X^i` (`lo = bits 0..63`,
//! `hi = bits 64..127`), with embedded subfield chain `F_4 ⊂ F_{2^8} ⊂ F_{2^128}`.
//!
//! Hardware acceleration:
//! - Scalar: Karatsuba 3-CLMUL + 2-CLMUL Barrett `0x87` reduction (x86-64 `pclmulqdq`).
//! - AVX-512: 4-wide `VPCLMULQDQ` Karatsuba (3 product CLMULs + 2 reduction CLMULs = 5 CLMULs/4 lanes)
//!   and deferred-reduction 4-wide Karatsuba accumulator `Poly128Acc4` (3 CLMULs/4 MACs).

use core::{
    fmt,
    iter::{Product, Sum},
    mem::ManuallyDrop,
    ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign},
};

use rand::Rng;

use super::{BinaryField, private};

/// Primitive element `ω ∈ F_4 \ F_2 ⊂ GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)` with `ω^2 + ω + 1 = 0`.
pub(crate) const POLY128_OMEGA: u128 = 0x295a_c0b1_f473_1af9_676a_ac9f_a4b2_0b09;
/// `ω^2 = ω + 1`.
pub(crate) const POLY128_OMEGA2: u128 = 0x295a_c0b1_f473_1af9_676a_ac9f_a4b2_0b08;

/// Full-rank Cantor basis `{v_0, ..., v_127}` in `Poly128` satisfying `v_0 = 1`, `v_1 = ω`,
/// and `v_i^2 + v_i = v_{i-1}` for all `1 <= i < 128`.
pub(crate) const CANTOR_BASIS_POLY128: [u128; 128] = [
    0x00000000000000000000000000000001,
    0x295ac0b1f4731af9676aac9fa4b20b09,
    0x8b49849339334e30987a355cbf0c842a,
    0xdb4a932e2cae3d8baca8c2a7190f676a,
    0x71af641f08dbd1a0990483806bffbe0c,
    0x413f8105dc1d997a87f4698208a636a8,
    0x4cf4b7439cbfbb84ec7759ca3488aee0,
    0x486fb01f93aa169afd8ee716e990cf14,
    0x6198d3a7b756c056bd3d5a025c8d370a,
    0x0dc76953ff0c60b6b90737fc25aa7262,
    0xe31c9792f78664d588ccb89e41b209d4,
    0xd25c0832c210b9a12e946ea96ad6d05c,
    0xded84ebe9ddb993941ca2ac718c66f54,
    0x1539a58a191c7fa4a6dcc5399d9abe34,
    0x83dbf0ee2237bc1bec9640a5ee6e1a48,
    0x1108811fa6e105167ec4ad73a79d9234,
    0x4cd5ff86b6afca582a9b4a313448019c,
    0x87714018d2bb68a11be5662429eac92c,
    0x388094789cd1e2103469148c97b24a36,
    0x8a50273f8a68521bd2ab0c0136fbef5e,
    0xf254d877d8e7f3d9d405ab804b19ec08,
    0xfb56704033ae839b1dfd0908c8f39c16,
    0xb3ba4dc56ff43e235ebd3a3b2849c6f4,
    0x34ada984d3c2f63a6a5f9c081c627b22,
    0x0dac192561c3a7c647b56ab19aa1c10a,
    0x87021f3dccbf45cd8b221fc7f23f480e,
    0x921fa6354fc5c763c170f65d5cda62e6,
    0x93faebc3d5a730d1afb174b0d7e24502,
    0xdfeb208e9d828b0dc5a6e2cd21e87d3e,
    0xf336f088e2b63fe33a99e7f3d0ec92e4,
    0x7923ab2019ee32a28cb421594992098a,
    0x6d5d755dfe01a8eed90824acf43d8a10,
    0x8aa6e35f559231d9228b30b62fd28930,
    0x3c07fdcf03cdffa6256ce9fe3f8e4e46,
    0x21b3b43340aa7274144a476993d9b978,
    0x687c7388bd45d68223316fb7bac06e46,
    0x6caf85927096d780981433a6c25ebe70,
    0xefb680dfe1aecf8525e0d5235c5032d2,
    0xd7553a7a497c570530bc42cea5ff2a2e,
    0xbb57c2f9fa4a4c2d6d39115afd081b70,
    0xd62cf333c6d2c1dbc72d716a4df30f64,
    0x38c51a84676a5cf4e0d83bff96393d4e,
    0xef9f26e86029917fcccb528985e4ec24,
    0xff81a309ebe2e55746bbfcfa300a55da,
    0x557c60e3c3dc4ae0f01ca71327bda8f6,
    0x28c180514795fd3a8ec6a98f24981434,
    0x6c27c682ed896e081ec54dd3773561d6,
    0x8b2badbf09d80f272feb5b524809670e,
    0x97b7fd7f1ab58e1dde105c95f2e5d81a,
    0x74a170a7a5c218940bdfee891500920c,
    0xc2888147615d3635264124e8956e50b4,
    0xf691c2ac9633c2e17e2bbd1b7209fc76,
    0xfa18352f0182e18b2fd92a69defb0e2c,
    0x1953c1dda129ff8eb21843059ae0a580,
    0x2ccb57df19abe7b4013db825792cb2ba,
    0xc68799057facba5dc12408f605b828c6,
    0xf69fa10ca36e868b5fe10b7b8ea09f9c,
    0xd3157bb56b06d12345fa042ff8359418,
    0x75cfa5ecafdb51e0b2bd413c0bd8296a,
    0x24d7c92b6b8a3bb4b9d3f6f3a6e57b04,
    0xebaf6b5e60d9b60780fea0d7f28831fa,
    0xd6a5ead6eb79cf110bfe2fad2db6a736,
    0x39daaa3954e7650ef5e4884c1910cd84,
    0x09bb921750fbedbc538e903dd941bb24,
    0x49d5f98a4bcc4e6850e95d80c7e3b28c,
    0x056cad5caaf2c5faaa5b61f13b7aab50,
    0x28d5828b3dca32f64c41f36fe2188f26,
    0x085d4de524d3d742185d83998bbae96e,
    0xcb4f06da7f928785c946d2a5556165c2,
    0xdab10d4957e8d78b31c61b1938afc2c2,
    0x598783968403df82fca75dba35a550e2,
    0x05229daefe432d10ec036e37409682f6,
    0x28cb4abda8fd5f4440a83908d8f0abc8,
    0x0846619b941b3b3e1bd8c80060fd0e74,
    0x863d93c8c4a8ff83a78b71fe20a78cc8,
    0x9396db9cd1d3801bc5351151f4f76ce4,
    0xf68f21e59d7f318dae5cc0783e50d196,
    0xfbb32d3dec0ed7d13af9aae85797e340,
    0xffbb412fdc9ef4972069876a2193ffae,
    0x5555aeae7f440364f54fef0f7347cbe2,
    0xe63f0f81104fd2b37252a15c077d9368,
    0x788aa83ae8cd6f54eeaa3834550f7d6a,
    0x09e2577f4439ae76c2ddd711e3f99c02,
    0xe29e7fccd46b26bfb9a7cc5ca0e6fc38,
    0xd2b075c632e5cdd535d03cd278ec9690,
    0x3836e1918e46da76ca3443c3683e22e6,
    0x45ee337a578706e232fb8c683338d9d6,
    0x009e0a97302f4b5ebdf9af0f606a012e,
    0x82b155089e997bab8424d956fc46ee06,
    0xbbd320c093a0decf948d547bf5d27554,
    0x54cfaa99780cec924b5d6de474422170,
    0x280ac93de8085ace938d1928f4f2ebc6,
    0x6c8a3ea25897d08e156904eec3c2050c,
    0xa2fc2850201e278d4968b9018159ed46,
    0x50994f5e2f6cbb263a19ed83ac55ff06,
    0x82fb1701f796fa9b4fc2f595e5fd9f6e,
    0xbbd851d9103cfc899dc4424ff2397f40,
    0x9bfc022c42379921aedbc7c4916937a0,
    0x3dbd7101ecf19c886f14b933aefdd32a,
    0x08634e82b3780bb266d422f3cdd08f32,
    0x6020538e07c3f10a29129156b217e898,
    0xa6453a3abb1819f1415923c2446ec772,
    0xfae38490720d1bfbed441ab0b14bdf38,
    0xd6ad74acc41aee775131fa0723a87bdc,
    0x929036af000018491031ff1790347eac,
    0xf6985177e2c8ad89bb147be03476deee,
    0xb6c8d5ca8d526a61577ecae73fa5a300,
    0xfa05c944191c1205a56c3106effdfaa2,
    0xb2507f1b8c36a62f599ff14c79d388e0,
    0x1d7dbd4afa5ca58c140b2fceb8057050,
    0xaefba5263fb8a6a3a14655793b0efab6,
    0xffea7eb0be36f8c5d5e8913b20f35610,
    0xffb32268a134b1770d39162d2e6bf7fe,
    0xd718819864d6d2fd78353a385f5ca092,
    0xde948bc997f4538b71b04c44abf21692,
    0x3c6ecc4d1e4c5ffcc80140f877f2007c,
    0xa278128ddf75a3a38060a279e81f9fca,
    0x1d0b25c5cfeb0f685a652867933bc35e,
    0x2d3f90db9d921f5631367c2a3b5d2b6c,
    0x0966f2cdb4f68346362d0d32e8cf5100,
    0x87e31c065e569d67ab8ca46b93e676dc,
    0x5deb967c17345ec2263022170f7285b8,
    0x608f680c1fa13766db7dbf86db96b3f6,
    0xc3007842842c401f564adb3abbd24a96,
    0x5d31e3ee7f9c82fc8200f0bb68b45d5a,
    0xcb3c40421fc5f5f53e564d374e3c3ee6,
    0xdb2510f5d8ea976f28a8829a078c2d86,
    0x3f53b409cbdfe754efda8bdfe07b96b8,
];

/// `GF(2^128) = GF(2)[X] / (X^128 + X^7 + X^2 + X + 1)` stored as little-endian `u128`.
#[derive(Clone, Copy, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
#[repr(transparent)]
pub struct Poly128(pub u128);

impl Poly128 {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const OMEGA: Self = Self(POLY128_OMEGA);
    pub const OMEGA2: Self = Self(POLY128_OMEGA2);
    pub const NUM_BYTES: usize = 16;
    pub const LOG_BITS: usize = 7;
    pub const BITS: usize = 128;

    #[inline(always)]
    pub const fn from_repr(raw: u128) -> Self {
        Self(raw)
    }

    #[inline(always)]
    pub const fn to_repr(self) -> u128 {
        self.0
    }

    #[inline(always)]
    pub const fn from_lo_hi(lo: u64, hi: u64) -> Self {
        Self((lo as u128) | ((hi as u128) << 64))
    }

    #[inline(always)]
    pub const fn lo(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    pub const fn hi(self) -> u64 {
        (self.0 >> 64) as u64
    }

    #[inline(always)]
    pub const fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_le_bytes(bytes))
    }

    #[inline(always)]
    pub const fn to_le_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    /// Extract bit `j ∈ 0..128` (coefficient of `X^j` in the polynomial basis).
    #[inline(always)]
    pub const fn bit(self, j: usize) -> bool {
        ((self.0 >> j) & 1) != 0
    }

    /// Return the polynomial basis vector `X^j` for `j ∈ 0..128`.
    #[inline(always)]
    pub const fn basis_power(j: usize) -> Self {
        Self(1u128 << j)
    }

    /// Multiply by the generator `X`: single shift + conditional XOR with `0x87`.
    #[inline(always)]
    #[must_use]
    pub const fn mul_x(self) -> Self {
        let carry = (self.0 >> 127) as u64;
        let mask = 0u64.wrapping_sub(carry);
        Self((self.0 << 1) ^ ((0x87u64 & mask) as u128))
    }

    /// Multiplicative inverse via Itoh-Tsujii addition chain for `2^128 - 2` (127 squarings + 11 muls).
    #[inline]
    pub fn try_inverse_impl(self) -> Option<Self> {
        if self.0 == 0 {
            return None;
        }
        let mut acc = self;
        let mut cur = self;
        let mut k = 0;
        while k + 1 < 7 {
            let mut shifted = cur;
            for _ in 0..(1usize << k) {
                shifted = shifted.square();
            }
            cur = shifted * cur;
            for _ in 0..(1usize << (k + 1)) {
                acc = acc.square();
            }
            acc *= cur;
            k += 1;
        }
        Some(acc.square())
    }
}

impl private::Sealed for Poly128 {}

impl fmt::Debug for Poly128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Poly128({:#034x})", self.0)
    }
}

impl Add for Poly128 {
    type Output = Self;
    #[inline(always)]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl AddAssign for Poly128 {
    #[inline(always)]
    #[allow(clippy::suspicious_op_assign_impl)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Sub for Poly128 {
    type Output = Self;
    #[inline(always)]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}

impl SubAssign for Poly128 {
    #[inline(always)]
    #[allow(clippy::suspicious_op_assign_impl)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 ^= rhs.0;
    }
}

impl Mul for Poly128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(mul_poly128_scalar(self.0, rhs.0))
    }
}

impl MulAssign for Poly128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        self.0 = mul_poly128_scalar(self.0, rhs.0);
    }
}

impl Sum for Poly128 {
    #[inline]
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, b| a + b)
    }
}

impl<'a> Sum<&'a Self> for Poly128 {
    #[inline]
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, &b| a + b)
    }
}

impl Product for Poly128 {
    #[inline]
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, |a, b| a * b)
    }
}

impl BinaryField for Poly128 {
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;
    const OMEGA: Self = Self::OMEGA;
    const OMEGA2: Self = Self::OMEGA2;
    const NUM_BYTES: usize = 16;
    const LOG_BITS: usize = 7;
    const BITS: usize = 128;

    #[inline(always)]
    fn from_bool(b: bool) -> Self {
        Self(u128::from(b))
    }

    #[inline(always)]
    fn from_u128_le(v: u128) -> Self {
        Self(v)
    }

    #[inline(always)]
    fn to_u128_le(self) -> u128 {
        self.0
    }

    #[inline(always)]
    fn from_le_bytes_slice(bytes: &[u8]) -> Self {
        Self(u128::from_le_bytes(bytes[..16].try_into().unwrap()))
    }

    #[inline(always)]
    fn write_le_bytes(self, out: &mut [u8]) {
        out[..16].copy_from_slice(&self.0.to_le_bytes());
    }

    #[inline]
    fn random(rng: &mut impl Rng) -> Self {
        let mut buf = [0u8; 16];
        rng.fill_bytes(&mut buf);
        Self::from_le_bytes(buf)
    }

    #[inline(always)]
    fn mul_omega(self) -> Self {
        Self(mul_poly128_scalar(self.0, POLY128_OMEGA))
    }

    #[inline(always)]
    fn square(self) -> Self {
        Self(square_poly128_scalar(self.0))
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        self.try_inverse_impl()
    }

    #[inline(always)]
    fn cantor_basis(i: usize) -> Self {
        Self(CANTOR_BASIS_POLY128[i])
    }

    #[inline]
    fn scale_slice(src: &[Self], dst: &mut [Self], mult: Self) {
        scale_slice_poly128(src, dst, mult);
    }

    #[inline]
    fn scale_slice_inplace(values: &mut [Self], mult: Self) {
        scale_slice_poly128_inplace(values, mult);
    }

    #[inline]
    fn zero_vec(len: usize) -> Vec<Self> {
        let mut raw = ManuallyDrop::new(vec![0u128; len]);
        // SAFETY: `Poly128` is `#[repr(transparent)]` over `u128` with zero canonical.
        unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast(), raw.len(), raw.capacity()) }
    }
}

// ============================================================================
// Scalar Arithmetic (PCLMULQDQ Karatsuba + 2-CLMUL 0x87 Reduction & Portable)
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

/// Fold 256-bit polynomial `(r0:r1:r2:r3)` modulo `X^128 + X^7 + X^2 + X + 1`.
#[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
#[inline(always)]
fn ghash_reduce_u64(r0: u64, r1: u64, r2: u64, r3: u64) -> u128 {
    let s1_lo = r2 << 1;
    let s1_hi = (r3 << 1) | (r2 >> 63);
    let s2_lo = r2 << 2;
    let s2_hi = (r3 << 2) | (r2 >> 62);
    let s7_lo = r2 << 7;
    let s7_hi = (r3 << 7) | (r2 >> 57);

    let t_lo = r2 ^ s1_lo ^ s2_lo ^ s7_lo;
    let t_hi = r3 ^ s1_hi ^ s2_hi ^ s7_hi;

    let ov = (r3 >> 63) ^ (r3 >> 62) ^ (r3 >> 57);
    let corr = ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);

    let lo = r0 ^ t_lo ^ corr;
    let hi = r1 ^ t_hi;
    u128::from(lo) | (u128::from(hi) << 64)
}

#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[inline(always)]
unsafe fn reduce_poly128_sse(
    p0: core::arch::x86_64::__m128i,
    mid: core::arch::x86_64::__m128i,
    p2: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    unsafe {
        let poly = _mm_set_epi64x(0, 0x87);
        let t1 = _mm_xor_si128(
            _mm_xor_si128(mid, _mm_slli_si128::<8>(p2)),
            _mm_clmulepi64_si128::<0x01>(p2, poly),
        );
        _mm_xor_si128(
            _mm_xor_si128(p0, _mm_slli_si128::<8>(t1)),
            _mm_clmulepi64_si128::<0x01>(t1, poly),
        )
    }
}

#[inline(always)]
pub(crate) fn mul_poly128_scalar(x: u128, y: u128) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        use core::{arch::x86_64::*, mem::transmute};
        let a = transmute::<u128, __m128i>(x);
        let b = transmute::<u128, __m128i>(y);
        let p0 = _mm_clmulepi64_si128::<0x00>(a, b);
        let p2 = _mm_clmulepi64_si128::<0x11>(a, b);
        let a_sum = _mm_xor_si128(a, _mm_srli_si128::<8>(a));
        let b_sum = _mm_xor_si128(b, _mm_srli_si128::<8>(b));
        let pm = _mm_clmulepi64_si128::<0x00>(a_sum, b_sum);
        let mid = _mm_xor_si128(_mm_xor_si128(p0, p2), pm);
        transmute::<__m128i, u128>(reduce_poly128_sse(p0, mid, p2))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    {
        let a0 = x as u64;
        let a1 = (x >> 64) as u64;
        let b0 = y as u64;
        let b1 = (y >> 64) as u64;
        let p0 = clmul_u64_portable(a0, b0);
        let p2 = clmul_u64_portable(a1, b1);
        let pm = clmul_u64_portable(a0 ^ a1, b0 ^ b1);
        let mid = pm ^ p0 ^ p2;
        ghash_reduce_u64(
            p0 as u64,
            (p0 >> 64) as u64 ^ (mid as u64),
            (p2 as u64) ^ ((mid >> 64) as u64),
            (p2 >> 64) as u64,
        )
    }
}

#[inline(always)]
pub(crate) fn square_poly128_scalar(x: u128) -> u128 {
    #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
    unsafe {
        use core::{arch::x86_64::*, mem::transmute};
        let a = transmute::<u128, __m128i>(x);
        let p0 = _mm_clmulepi64_si128::<0x00>(a, a);
        let p2 = _mm_clmulepi64_si128::<0x11>(a, a);
        let poly = _mm_set_epi64x(0, 0x87);
        let t1 = _mm_xor_si128(
            _mm_slli_si128::<8>(p2),
            _mm_clmulepi64_si128::<0x01>(p2, poly),
        );
        let res = _mm_xor_si128(
            _mm_xor_si128(p0, _mm_slli_si128::<8>(t1)),
            _mm_clmulepi64_si128::<0x01>(t1, poly),
        );
        transmute::<__m128i, u128>(res)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "pclmulqdq")))]
    {
        let a0 = x as u64;
        let a1 = (x >> 64) as u64;
        let p0 = clmul_u64_portable(a0, a0);
        let p2 = clmul_u64_portable(a1, a1);
        ghash_reduce_u64(p0 as u64, (p0 >> 64) as u64, p2 as u64, (p2 >> 64) as u64)
    }
}

// ============================================================================
// AVX-512 VPCLMULQDQ 4-Wide Kernels & Deferred Karatsuba Accumulator
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
pub(crate) mod avx512 {
    use core::{arch::x86_64::*, mem::transmute};

    use super::{POLY128_OMEGA, Poly128, reduce_poly128_sse};

    #[inline(always)]
    pub(crate) unsafe fn load_128x4(ptr: *const Poly128) -> __m512i {
        unsafe { _mm512_loadu_si512(ptr.cast()) }
    }

    #[inline(always)]
    pub(crate) unsafe fn store_128x4(ptr: *mut Poly128, v: __m512i) {
        unsafe { _mm512_storeu_si512(ptr.cast(), v) }
    }

    #[inline(always)]
    pub(crate) unsafe fn broadcast_128x4(val: Poly128) -> __m512i {
        unsafe { _mm512_broadcast_i32x4(transmute::<u128, __m128i>(val.0)) }
    }

    #[inline(always)]
    pub(crate) unsafe fn prep_sum_128x4(v: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(v, _mm512_bsrli_epi128::<8>(v)) }
    }

    #[inline(always)]
    unsafe fn poly_x4() -> __m512i {
        unsafe { _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87) }
    }

    /// 2-stage `0x87` reduction of unreduced 256-bit polynomial `p0 + mid*X^64 + p2*X^128` across 4 lanes.
    #[inline(always)]
    pub(crate) unsafe fn reduce_128x4(p0: __m512i, mid: __m512i, p2: __m512i) -> __m512i {
        unsafe {
            let poly = poly_x4();
            let t1 = _mm512_ternarylogic_epi64::<0x96>(
                mid,
                _mm512_bslli_epi128::<8>(p2),
                _mm512_clmulepi64_epi128::<0x01>(p2, poly),
            );
            _mm512_ternarylogic_epi64::<0x96>(
                p0,
                _mm512_bslli_epi128::<8>(t1),
                _mm512_clmulepi64_epi128::<0x01>(t1, poly),
            )
        }
    }

    /// Multiply 4 `Poly128` lanes using 3 Karatsuba `VPCLMULQDQ` + 2 reduction `VPCLMULQDQ`.
    #[inline(always)]
    pub(crate) unsafe fn mul_128x4_prepped(
        left: __m512i,
        right: __m512i,
        right_sum: __m512i,
    ) -> __m512i {
        unsafe {
            let p0 = _mm512_clmulepi64_epi128::<0x00>(left, right);
            let p2 = _mm512_clmulepi64_epi128::<0x11>(left, right);
            let left_sum = _mm512_xor_si512(left, _mm512_bsrli_epi128::<8>(left));
            let pm = _mm512_clmulepi64_epi128::<0x00>(left_sum, right_sum);
            let mid = _mm512_ternarylogic_epi64::<0x96>(p0, p2, pm);
            reduce_128x4(p0, mid, p2)
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn mul_128x4(left: __m512i, right: __m512i) -> __m512i {
        unsafe { mul_128x4_prepped(left, right, prep_sum_128x4(right)) }
    }

    /// Multiply 4 `Poly128` lanes by the fixed `F_4` constant `ω`.
    #[inline(always)]
    pub(crate) unsafe fn mul_omega_128x4(v: __m512i) -> __m512i {
        unsafe {
            let w = broadcast_128x4(Poly128(POLY128_OMEGA));
            let ws = prep_sum_128x4(w);
            mul_128x4_prepped(v, w, ws)
        }
    }

    /// Deferred-reduction Karatsuba accumulator for 4 parallel `Poly128` lanes (3 CLMULs/4 MACs).
    #[derive(Clone, Copy)]
    pub(crate) struct Acc128x4 {
        pub(crate) p0: __m512i,
        pub(crate) p2: __m512i,
        pub(crate) pm: __m512i,
    }

    impl Acc128x4 {
        #[inline(always)]
        pub(crate) unsafe fn zero() -> Self {
            unsafe {
                let z = _mm512_setzero_si512();
                Self {
                    p0: z,
                    p2: z,
                    pm: z,
                }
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
                self.p0 = _mm512_xor_si512(self.p0, _mm512_clmulepi64_epi128::<0x00>(left, right));
                self.p2 = _mm512_xor_si512(self.p2, _mm512_clmulepi64_epi128::<0x11>(left, right));
                let left_sum = _mm512_xor_si512(left, _mm512_bsrli_epi128::<8>(left));
                self.pm = _mm512_xor_si512(
                    self.pm,
                    _mm512_clmulepi64_epi128::<0x00>(left_sum, right_sum),
                );
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn mac(&mut self, left: __m512i, right: __m512i) {
            unsafe {
                self.mac_prepped(left, right, prep_sum_128x4(right));
            }
        }

        #[inline(always)]
        pub(crate) unsafe fn reduce(self) -> __m512i {
            unsafe {
                let mid = _mm512_ternarylogic_epi64::<0x96>(self.p0, self.p2, self.pm);
                reduce_128x4(self.p0, mid, self.p2)
            }
        }

        /// Horizontally XOR the 4 unreduced lanes and perform a single 128-bit reduction.
        #[inline(always)]
        pub(crate) unsafe fn reduce_horizontal(self) -> Poly128 {
            unsafe {
                let xor4 = |v: __m512i| -> __m128i {
                    let lo = _mm512_castsi512_si256(v);
                    let hi = _mm512_extracti64x4_epi64::<1>(v);
                    let folded = _mm256_xor_si256(lo, hi);
                    _mm_xor_si128(
                        _mm256_castsi256_si128(folded),
                        _mm256_extracti128_si256::<1>(folded),
                    )
                };
                let p0 = xor4(self.p0);
                let p2 = xor4(self.p2);
                let pm = xor4(self.pm);
                let mid = _mm_xor_si128(_mm_xor_si128(p0, p2), pm);
                Poly128(transmute::<__m128i, u128>(reduce_poly128_sse(p0, mid, p2)))
            }
        }
    }

    #[inline]
    pub(crate) fn scale_slice_128(src: &[Poly128], dst: &mut [Poly128], mult: Poly128) {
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

    #[inline]
    pub(crate) fn scale_slice_128_inplace(values: &mut [Poly128], mult: Poly128) {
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
}

#[inline]
pub(crate) fn scale_slice_poly128(src: &[Poly128], dst: &mut [Poly128], mult: Poly128) {
    assert_eq!(src.len(), dst.len());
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
    for (&s, d) in src.iter().zip(dst) {
        *d = s * mult;
    }
}

#[inline]
pub(crate) fn scale_slice_poly128_inplace(values: &mut [Poly128], mult: Poly128) {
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
    for v in values {
        *v *= mult;
    }
}

/// Portable elementwise multiply `dst[i] = src[i] * mult[i]` (4-wide AVX-512 VPCLMULQDQ when available).
#[inline]
pub(crate) fn mul_slice_poly128(src: &[Poly128], mult: &[Poly128], dst: &mut [Poly128]) {
    assert_eq!(src.len(), mult.len());
    assert_eq!(src.len(), dst.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        let (sc, st) = src.as_chunks::<4>();
        let (mc, mt) = mult.as_chunks::<4>();
        let (dc, dt) = dst.as_chunks_mut::<4>();
        unsafe {
            for ((s, m), d) in sc.iter().zip(mc).zip(dc) {
                let a = avx512::load_128x4(s.as_ptr());
                let b = avx512::load_128x4(m.as_ptr());
                avx512::store_128x4(d.as_mut_ptr(), avx512::mul_128x4(a, b));
            }
        }
        for ((&s, &m), d) in st.iter().zip(mt).zip(dt) {
            *d = s * m;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    for ((&s, &m), d) in src.iter().zip(mult).zip(dst) {
        *d = s * m;
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn mul_ref(mut a: u128, mut b: u128) -> u128 {
        let mut res = 0u128;
        while b != 0 {
            if b & 1 != 0 {
                res ^= a;
            }
            b >>= 1;
            let carry = a >> 127;
            a <<= 1;
            if carry != 0 {
                a ^= 0x87;
            }
        }
        res
    }

    #[test]
    fn poly128_axioms_cantor_and_simd_match_reference() {
        assert_eq!(size_of::<Poly128>(), 16);
        assert_eq!(
            Poly128::OMEGA.square() + Poly128::OMEGA + Poly128::ONE,
            Poly128::ZERO
        );
        assert_eq!(Poly128::OMEGA * Poly128::OMEGA2, Poly128::ONE);
        assert_eq!(Poly128::cantor_basis(0), Poly128::ONE);
        assert_eq!(Poly128::cantor_basis(1), Poly128::OMEGA);
        for i in 1..128 {
            let v = Poly128::cantor_basis(i);
            assert_eq!(v.square() + v, Poly128::cantor_basis(i - 1), "Cantor v_{i}");
        }

        // Edge cases including all-ones
        for &(x, y) in &[
            (0u128, 0u128),
            (1, 1),
            (u128::MAX, u128::MAX),
            (1u128 << 127, 1u128 << 127),
            (1u128 << 127, 2),
            (POLY128_OMEGA, POLY128_OMEGA2),
        ] {
            assert_eq!((Poly128(x) * Poly128(y)).0, mul_ref(x, y));
            assert_eq!(Poly128(x).square().0, mul_ref(x, x));
            assert_eq!(Poly128(x).mul_x().0, mul_ref(x, 2));
        }

        let mut rng = StdRng::seed_from_u64(0x2026_1228);
        let a: Vec<Poly128> = (0..67).map(|_| Poly128::random(&mut rng)).collect();
        let b: Vec<Poly128> = (0..67).map(|_| Poly128::random(&mut rng)).collect();
        for i in 0..a.len() {
            assert_eq!((a[i] * b[i]).0, mul_ref(a[i].0, b[i].0));
            assert_eq!(a[i].square().0, mul_ref(a[i].0, a[i].0));
            assert_eq!(a[i].mul_omega(), a[i] * Poly128::OMEGA);
            if a[i] != Poly128::ZERO {
                assert_eq!(a[i] * a[i].try_inverse().unwrap(), Poly128::ONE);
            }
        }

        let m = Poly128::random(&mut rng);
        let mut scaled = Poly128::zero_vec(a.len());
        Poly128::scale_slice(&a, &mut scaled, m);
        for (i, &s) in scaled.iter().enumerate() {
            assert_eq!(s, a[i] * m);
        }
        let mut prod = Poly128::zero_vec(a.len());
        mul_slice_poly128(&a, &b, &mut prod);
        for (i, &p) in prod.iter().enumerate() {
            assert_eq!(p, a[i] * b[i]);
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "vpclmulqdq"
        ))]
        unsafe {
            let mut acc = avx512::Acc128x4::zero();
            let mut expected = Poly128::ZERO;
            for i in (0..64).step_by(4) {
                let va = avx512::load_128x4(a.as_ptr().add(i));
                let vb = avx512::load_128x4(b.as_ptr().add(i));
                acc.mac(va, vb);
                for j in 0..4 {
                    expected += a[i + j] * b[i + j];
                }
                let mut w_out = [Poly128::ZERO; 4];
                avx512::store_128x4(w_out.as_mut_ptr(), avx512::mul_omega_128x4(va));
                for j in 0..4 {
                    assert_eq!(w_out[j], a[i + j].mul_omega());
                }
            }
            assert_eq!(acc.reduce_horizontal(), expected);
        }
    }
}
