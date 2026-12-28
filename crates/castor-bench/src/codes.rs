//! Table 3: Pure online matrix encoders for all five binary-field linear code families over
//! `Poly128 = GF(2^128)` (column-major layout `msg[col * rows + row]`, no setup or Merkle hashing).
//!
//! 1. Additive subspace RS code (`[LCH14, DP24]`, `rho = 1/2`) via `flock_core::ntt::AdditiveNttF128`
//! 2. Ternary-group binary-field QA code (`[LLXYY26b]`, `rho = 1/2`, zero-padded to `3^ceil(log3 k)`)
//! 3. Sketch + RS code `Bolt-max` (`[GNR26]`, `rho = 4/5`, Capalbo `d=8/64` expander from `bolt-rs` + RS on `k/8`)
//! 4. Packed RAA code `Blaze` (`[BCF+25]`, `rho = 1/4`, repeat 4x + 2 random perms + prefix-XOR)
//! 5. Castor QA code Algorithm 1 (`rho = 1/2`, `c = 2`)
//! 6. Castor QA code Algorithm 1 (`rho = 1/4`, `c = 4`)

use bolt_rs::{binary_fields::BinaryElem8, expander::ExpanderMatrix};
use castor::{
    AlignedBuf,
    algebra::{
        fields::{BinaryField, Poly128},
        qa::QaEncoder,
    },
};
use clap::ValueEnum;
use flock_core::ntt::AdditiveNttF128;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::common::{poly128_slice_as_f128, poly128_slice_as_f128_mut};

/// All six Table 3 linear-code benchmark schemes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CodeScheme {
    AdditiveRs,
    TernaryQa,
    BoltMax,
    BlazeRaa,
    CastorHalf,
    CastorQuarter,
}

impl CodeScheme {
    pub const ALL: [Self; 6] = [
        Self::AdditiveRs,
        Self::TernaryQa,
        Self::BoltMax,
        Self::BlazeRaa,
        Self::CastorHalf,
        Self::CastorQuarter,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::AdditiveRs => "additive-rs",
            Self::TernaryQa => "ternary-qa",
            Self::BoltMax => "bolt-max",
            Self::BlazeRaa => "blaze-raa",
            Self::CastorHalf => "castor-half",
            Self::CastorQuarter => "castor-quarter",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::AdditiveRs => "Additive RS [LCH14, DP24]",
            Self::TernaryQa => "Ternary QA [LLXYY26b]",
            Self::BoltMax => "Sketch+RS Bolt-max [GNR26]",
            Self::BlazeRaa => "Packed RAA Blaze [BCF+25]",
            Self::CastorHalf => "Castor QA Alg.1 (rho=1/2)",
            Self::CastorQuarter => "Castor QA Alg.1 (rho=1/4)",
        }
    }

    pub fn rate_label(self) -> &'static str {
        match self {
            Self::AdditiveRs | Self::TernaryQa | Self::CastorHalf => "1/2",
            Self::BoltMax => "4/5",
            Self::BlazeRaa | Self::CastorQuarter => "1/4",
        }
    }
}

/// Zero-copy encoded output buffer returned by Table 3 encoders.
pub enum EncodedBuf {
    Vec(Vec<Poly128>),
    Aligned(AlignedBuf<Poly128>),
}

impl AsRef<[Poly128]> for EncodedBuf {
    fn as_ref(&self) -> &[Poly128] {
        match self {
            Self::Vec(v) => v.as_slice(),
            Self::Aligned(a) => a,
        }
    }
}

/// Common online matrix encoder interface for Table 3.
/// Input `msg` has length `rows * cols` in column-major order (`msg[col * rows + row]`).
pub trait MatrixCodeEncoder: Send + Sync {
    fn scheme(&self) -> CodeScheme;
    fn rows(&self) -> usize;
    fn msg_cols(&self) -> usize;
    fn codeword_cols(&self) -> usize;

    /// Pure online matrix encoding returning the encoded matrix (or parity columns for systematic
    /// encoders, matching the exact online computation required to produce the full codeword).
    fn encode(&self, msg: &[Poly128]) -> EncodedBuf;
}

/// Construct any Table 3 encoder for `(rows, cols)` (offline setup excluded from encode timing).
pub fn build_encoder(
    scheme: CodeScheme,
    rows: usize,
    cols: usize,
    seed: u64,
) -> Box<dyn MatrixCodeEncoder> {
    assert!(
        cols.is_power_of_two() && cols >= 64,
        "cols must be a power of two >= 64"
    );
    assert!(rows >= 1);
    match scheme {
        CodeScheme::AdditiveRs => Box::new(AdditiveRsEncoder::new(rows, cols)),
        CodeScheme::TernaryQa => Box::new(TernaryQaEncoder::new(rows, cols, seed)),
        CodeScheme::BoltMax => Box::new(BoltMaxEncoder::new(rows, cols, seed)),
        CodeScheme::BlazeRaa => Box::new(BlazeRaaEncoder::new(rows, cols, seed)),
        CodeScheme::CastorHalf => Box::new(CastorQaEncoder::new(rows, cols, 2, seed)),
        CodeScheme::CastorQuarter => Box::new(CastorQaEncoder::new(rows, cols, 4, seed)),
    }
}

// ============================================================================
// 1. Additive Subspace RS Code [LCH14, DP24] via `flock_core::ntt::AdditiveNttF128`
// ============================================================================

pub struct AdditiveRsEncoder {
    rows: usize,
    cols: usize,
    ntt: AdditiveNttF128,
}

impl AdditiveRsEncoder {
    pub fn new(rows: usize, cols: usize) -> Self {
        let log_k = cols.ilog2() as usize;
        let ntt = AdditiveNttF128::standard(log_k + 1);
        Self { rows, cols, ntt }
    }
}

impl MatrixCodeEncoder for AdditiveRsEncoder {
    fn scheme(&self) -> CodeScheme {
        CodeScheme::AdditiveRs
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn msg_cols(&self) -> usize {
        self.cols
    }

    fn codeword_cols(&self) -> usize {
        self.cols * 2
    }

    fn encode(&self, msg: &[Poly128]) -> EncodedBuf {
        assert_eq!(msg.len(), self.rows * self.cols);
        let mut out = Poly128::zero_vec(self.rows * self.cols * 2);
        let src_f = poly128_slice_as_f128(msg);
        let dst_f = poly128_slice_as_f128_mut(&mut out);
        self.ntt
            .forward_transform_interleaved_from_message(dst_f, src_f, self.rows);
        EncodedBuf::Vec(out)
    }
}

// ============================================================================
// 2. Ternary-Group Binary-Field QA Code [LLXYY26b] (rho = 1/2, padded to 3^d)
// ============================================================================

pub struct TernaryQaEncoder {
    rows: usize,
    cols: usize,
    dim: usize,
    padded_cols: usize,
    /// Offline random spectrum multipliers in GF(2^128) (length `3^dim`).
    spectrum: Vec<Poly128>,
}

impl TernaryQaEncoder {
    pub fn new(rows: usize, cols: usize, seed: u64) -> Self {
        let mut dim = 0usize;
        let mut padded_cols = 1usize;
        while padded_cols < cols {
            padded_cols *= 3;
            dim += 1;
        }
        let mut rng = StdRng::seed_from_u64(seed ^ 0x73_5141_0001);
        let spectrum: Vec<Poly128> = (0..padded_cols)
            .map(|_| {
                let mut v = Poly128::from_repr(rng.random::<u128>());
                while v == Poly128::ZERO {
                    v = Poly128::from_repr(rng.random::<u128>());
                }
                v
            })
            .collect();
        Self {
            rows,
            cols,
            dim,
            padded_cols,
            spectrum,
        }
    }

    pub fn padded_cols(&self) -> usize {
        self.padded_cols
    }

    /// Number of inner radix-3 axes whose contiguous block fits in ~512 KiB private L2.
    fn inner_axes(&self) -> usize {
        let col_bytes = self.rows * Poly128::NUM_BYTES;
        let mut inner_d = 0usize;
        let mut inner_cols = 1usize;
        while inner_d < self.dim && inner_cols * 3 * col_bytes <= 512 * 1024 {
            inner_cols *= 3;
            inner_d += 1;
        }
        inner_d.max(1).min(self.dim)
    }
}

#[inline(always)]
fn xor_col_into(dst: &mut [Poly128], src: &[Poly128]) {
    let dst_u64 = bytemuck::cast_slice_mut::<u8, u64>(Poly128::as_bytes_mut(dst));
    let src_u64 = bytemuck::cast_slice::<u8, u64>(Poly128::as_bytes(src));
    for (d, &s) in dst_u64.iter_mut().zip(src_u64.iter()) {
        *d ^= s;
    }
}

/// Forward 3-point DFT butterfly over GF(2^128) (char 2, `omega^2 + omega + 1 = 0`):
///   t  = x1 + x2
///   y0 = x0 + t
///   y1 = (x0 + x2) + omega * t
///   y2 = y1 + t
#[inline(always)]
fn radix3_butterfly_fwd(
    x0: &mut [Poly128],
    x1: &mut [Poly128],
    x2: &mut [Poly128],
    t_buf: &mut [Poly128],
    wt_buf: &mut [Poly128],
) {
    let n = x0.len();
    for i in 0..n {
        t_buf[i] = x1[i] + x2[i];
    }
    Poly128::scale_slice(t_buf, wt_buf, Poly128::OMEGA);
    for i in 0..n {
        let a = x0[i];
        let c = x2[i];
        let t = t_buf[i];
        let y0 = a + t;
        let y1 = (a + c) + wt_buf[i];
        let y2 = y1 + t;
        x0[i] = y0;
        x1[i] = y1;
        x2[i] = y2;
    }
}

/// Inverse 3-point DFT butterfly over GF(2^128) (`3 == 1 mod 2`, swaps `omega <-> omega^2`):
///   t  = y1 + y2
///   x0 = y0 + t
///   x1 = (y0 + y1) + omega * t
///   x2 = x1 + t
#[inline(always)]
fn radix3_butterfly_inv(
    y0: &mut [Poly128],
    y1: &mut [Poly128],
    y2: &mut [Poly128],
    t_buf: &mut [Poly128],
    wt_buf: &mut [Poly128],
) {
    let n = y0.len();
    for i in 0..n {
        t_buf[i] = y1[i] + y2[i];
    }
    Poly128::scale_slice(t_buf, wt_buf, Poly128::OMEGA);
    for i in 0..n {
        let a = y0[i];
        let b = y1[i];
        let t = t_buf[i];
        let x0 = a + t;
        let x1 = (a + b) + wt_buf[i];
        let x2 = x1 + t;
        y0[i] = x0;
        y1[i] = x1;
        y2[i] = x2;
    }
}

fn radix3_axes_inplace(
    buf: &mut [Poly128],
    rows: usize,
    total_cols: usize,
    axis_start: usize,
    axis_end: usize,
    forward: bool,
) {
    let mut t_buf = Poly128::zero_vec(rows);
    let mut wt_buf = Poly128::zero_vec(rows);
    let mut stride = 1usize;
    for _ in 0..axis_start {
        stride *= 3;
    }
    for _axis in axis_start..axis_end {
        let block = stride * 3;
        let mut base = 0usize;
        while base < total_cols {
            let b_slice = &mut buf[base * rows..(base + block) * rows];
            let (p0, rest) = b_slice.split_at_mut(stride * rows);
            let (p1, p2) = rest.split_at_mut(stride * rows);
            for j in 0..stride {
                let off = j * rows;
                if forward {
                    radix3_butterfly_fwd(
                        &mut p0[off..off + rows],
                        &mut p1[off..off + rows],
                        &mut p2[off..off + rows],
                        &mut t_buf,
                        &mut wt_buf,
                    );
                } else {
                    radix3_butterfly_inv(
                        &mut p0[off..off + rows],
                        &mut p1[off..off + rows],
                        &mut p2[off..off + rows],
                        &mut t_buf,
                        &mut wt_buf,
                    );
                }
            }
            base += block;
        }
        stride = block;
    }
}

fn radix3_outer_axes_par(
    buf: &mut [Poly128],
    rows: usize,
    total_cols: usize,
    axis_start: usize,
    axis_end: usize,
    forward: bool,
) {
    let mut stride = 1usize;
    for _ in 0..axis_start {
        stride *= 3;
    }
    for _axis in axis_start..axis_end {
        let block = stride * 3;
        let block_elems = block * rows;
        let stride_elems = stride * rows;
        let num_blocks = total_cols / block;
        // Parallelize across blocks if plenty of blocks; otherwise parallelize across column
        // offsets inside each block so 32 threads stay saturated all the way to the top axis.
        if num_blocks >= rayon::current_num_threads() * 2 {
            buf.par_chunks_exact_mut(block_elems).for_each(|b_slice| {
                let mut t_buf = Poly128::zero_vec(rows);
                let mut wt_buf = Poly128::zero_vec(rows);
                let (p0, rest) = b_slice.split_at_mut(stride_elems);
                let (p1, p2) = rest.split_at_mut(stride_elems);
                for j in 0..stride {
                    let off = j * rows;
                    if forward {
                        radix3_butterfly_fwd(
                            &mut p0[off..off + rows],
                            &mut p1[off..off + rows],
                            &mut p2[off..off + rows],
                            &mut t_buf,
                            &mut wt_buf,
                        );
                    } else {
                        radix3_butterfly_inv(
                            &mut p0[off..off + rows],
                            &mut p1[off..off + rows],
                            &mut p2[off..off + rows],
                            &mut t_buf,
                            &mut wt_buf,
                        );
                    }
                }
            });
        } else {
            let chunk_cols = (stride / (rayon::current_num_threads() * 4).max(1)).max(1);
            let chunk_elems = chunk_cols * rows;
            for b_slice in buf.chunks_exact_mut(block_elems) {
                let (p0, rest) = b_slice.split_at_mut(stride_elems);
                let (p1, p2) = rest.split_at_mut(stride_elems);
                p0.par_chunks_mut(chunk_elems)
                    .zip(p1.par_chunks_mut(chunk_elems))
                    .zip(p2.par_chunks_mut(chunk_elems))
                    .for_each(|((c0, c1), c2)| {
                        let mut t_buf = Poly128::zero_vec(rows);
                        let mut wt_buf = Poly128::zero_vec(rows);
                        for ((x0, x1), x2) in c0
                            .chunks_exact_mut(rows)
                            .zip(c1.chunks_exact_mut(rows))
                            .zip(c2.chunks_exact_mut(rows))
                        {
                            if forward {
                                radix3_butterfly_fwd(x0, x1, x2, &mut t_buf, &mut wt_buf);
                            } else {
                                radix3_butterfly_inv(x0, x1, x2, &mut t_buf, &mut wt_buf);
                            }
                        }
                    });
            }
        }
        stride = block;
    }
}

impl MatrixCodeEncoder for TernaryQaEncoder {
    fn scheme(&self) -> CodeScheme {
        CodeScheme::TernaryQa
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn msg_cols(&self) -> usize {
        self.cols
    }

    fn codeword_cols(&self) -> usize {
        // Systematic [m_padded | parity_padded] of length 2 * 3^d (base rate 1/2).
        2 * self.padded_cols
    }

    fn encode(&self, msg: &[Poly128]) -> EncodedBuf {
        assert_eq!(msg.len(), self.rows * self.cols);
        let rows = self.rows;
        let k_pad = self.padded_cols;
        let mut work = Poly128::zero_vec(rows * k_pad);
        // Copy message into prefix [0..k] (parallel when large).
        let copy_elems = rows * self.cols;
        if copy_elems >= 1 << 16 {
            work[..copy_elems]
                .par_chunks_mut(1 << 15)
                .zip(msg.par_chunks(1 << 15))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
        } else {
            work[..copy_elems].copy_from_slice(msg);
        }

        let inner_d = self.inner_axes();
        let inner_cols = 3usize.pow(inner_d as u32);
        let inner_elems = inner_cols * rows;

        // 1. Forward radix-3 FFT: L2-resident inner axes first, then outer axes.
        work.par_chunks_exact_mut(inner_elems).for_each(|block| {
            radix3_axes_inplace(block, rows, inner_cols, 0, inner_d, true);
        });
        if inner_d < self.dim {
            radix3_outer_axes_par(&mut work, rows, k_pad, inner_d, self.dim, true);
        }

        // 2. Spectrum multiplication by random offline multipliers.
        let chunk_cols = (k_pad / (rayon::current_num_threads() * 4).max(1)).max(1);
        work.par_chunks_mut(chunk_cols * rows)
            .zip(self.spectrum.par_chunks(chunk_cols))
            .for_each(|(w_chunk, s_chunk)| {
                for (col, &mult) in w_chunk.chunks_exact_mut(rows).zip(s_chunk.iter()) {
                    Poly128::scale_slice_inplace(col, mult);
                }
            });

        // 3. Inverse radix-3 FFT: outer axes first, then L2-resident inner axes.
        if inner_d < self.dim {
            radix3_outer_axes_par(&mut work, rows, k_pad, inner_d, self.dim, false);
        }
        work.par_chunks_exact_mut(inner_elems).for_each(|block| {
            radix3_axes_inplace(block, rows, inner_cols, 0, inner_d, false);
        });

        EncodedBuf::Vec(work)
    }
}

// ============================================================================
// 3. Sketch + RS Code `Bolt-max` [GNR26] (rho = 4/5 over GF(2^128))
// ============================================================================

pub struct BoltMaxEncoder {
    rows: usize,
    cols: usize,
    num_constraints: usize,
    /// Flattened Capalbo biregular expander constraint indices (`num_constraints * 64`),
    /// generated via `bolt_rs::expander::ExpanderMatrix::new_with_seed(cols, 8, 64, seed)`.
    constraint_cols: Vec<u32>,
    rs_ntt: AdditiveNttF128,
}

impl BoltMaxEncoder {
    pub const LEFT_DEGREE: usize = 8;
    pub const RIGHT_DEGREE: usize = 64;

    pub fn new(rows: usize, cols: usize, seed: u64) -> Self {
        assert!(
            cols >= 64 && cols % 8 == 0,
            "Bolt-max requires cols >= 64 divisible by 8"
        );
        let expander = ExpanderMatrix::<BinaryElem8>::new_with_seed(
            cols,
            Self::LEFT_DEGREE,
            Self::RIGHT_DEGREE,
            seed ^ 0xB017_0001,
        );
        let num_constraints = expander.num_constraints();
        assert_eq!(num_constraints, cols / 8);
        let mut constraint_cols = Vec::with_capacity(num_constraints * Self::RIGHT_DEGREE);
        for c in &expander.constraints {
            assert_eq!(c.len(), Self::RIGHT_DEGREE);
            for &(pos, _) in c {
                constraint_cols.push(pos as u32);
            }
        }
        let log_syn = num_constraints.ilog2() as usize;
        let rs_ntt = AdditiveNttF128::standard(log_syn + 1);
        Self {
            rows,
            cols,
            num_constraints,
            constraint_cols,
            rs_ntt,
        }
    }
}

impl MatrixCodeEncoder for BoltMaxEncoder {
    fn scheme(&self) -> CodeScheme {
        CodeScheme::BoltMax
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn msg_cols(&self) -> usize {
        self.cols
    }

    fn codeword_cols(&self) -> usize {
        // Systematic message (k) + RS parity of k/8 syndrome at rate 1/2 (k/4) => 5k/4 (rho = 4/5).
        self.cols + self.num_constraints * 2
    }

    fn encode(&self, msg: &[Poly128]) -> EncodedBuf {
        assert_eq!(msg.len(), self.rows * self.cols);
        let rows = self.rows;
        let num_c = self.num_constraints;

        // Step 1: GF(2) LDPC random-permutation sketch (each of k/8 syndrome cols = XOR of 64 input cols).
        let mut syndrome = Poly128::zero_vec(num_c * rows);
        let chunk_c = (num_c / (rayon::current_num_threads() * 4).max(1)).max(1);
        syndrome
            .par_chunks_mut(chunk_c * rows)
            .zip(
                self.constraint_cols
                    .par_chunks(chunk_c * Self::RIGHT_DEGREE),
            )
            .for_each(|(syn_chunk, idx_chunk)| {
                for (syn_col, indices) in syn_chunk
                    .chunks_exact_mut(rows)
                    .zip(idx_chunk.chunks_exact(Self::RIGHT_DEGREE))
                {
                    for &pos in indices {
                        let src_off = (pos as usize) * rows;
                        xor_col_into(syn_col, &msg[src_off..src_off + rows]);
                    }
                }
            });

        // Step 2: Half-rate additive RS encoding of the length-k/8 syndrome -> length-k/4 parity.
        let mut rs_parity = Poly128::zero_vec(num_c * 2 * rows);
        let syn_f = poly128_slice_as_f128(&syndrome);
        let par_f = poly128_slice_as_f128_mut(&mut rs_parity);
        self.rs_ntt
            .forward_transform_interleaved_from_message(par_f, syn_f, rows);
        EncodedBuf::Vec(rs_parity)
    }
}

// ============================================================================
// 4. Packed RAA Code `Blaze` [BCF+25] (rho = 1/4 over GF(2^128))
// ============================================================================

pub struct BlazeRaaEncoder {
    rows: usize,
    cols: usize,
    pi1: Vec<u32>,
    pi2: Vec<u32>,
}

impl BlazeRaaEncoder {
    pub const REPEAT: usize = 4;

    pub fn new(rows: usize, cols: usize, seed: u64) -> Self {
        let total_cols = cols * Self::REPEAT;
        assert!(total_cols <= u32::MAX as usize);
        let mut rng = StdRng::seed_from_u64(seed ^ 0xB1A2_E001);
        let mut pi1: Vec<u32> = (0..total_cols as u32).collect();
        pi1.shuffle(&mut rng);
        let mut pi2: Vec<u32> = (0..total_cols as u32).collect();
        pi2.shuffle(&mut rng);
        Self {
            rows,
            cols,
            pi1,
            pi2,
        }
    }

    pub fn pi1(&self) -> &[u32] {
        &self.pi1
    }

    pub fn pi2(&self) -> &[u32] {
        &self.pi2
    }
}

/// Column-wise prefix-XOR over `total_cols` columns of height `rows` (`Poly128`), using a single
/// sequential pass on 1 thread and a 2-pass parallel Blelloch scan across chunks on multi-thread.
pub fn prefix_xor_columns_inplace(buf: &mut [Poly128], rows: usize) {
    let total_cols = buf.len() / rows;
    if total_cols <= 1 {
        return;
    }
    let nthreads = rayon::current_num_threads();
    if nthreads <= 1 || total_cols < 4096 {
        let u64s = bytemuck::cast_slice_mut::<u8, u64>(Poly128::as_bytes_mut(buf));
        let stride = rows * 2;
        for c in 1..total_cols {
            let prev = (c - 1) * stride;
            let cur = c * stride;
            for i in 0..stride {
                u64s[cur + i] ^= u64s[prev + i];
            }
        }
        return;
    }

    let num_chunks = nthreads.min(total_cols / 64).max(1);
    let chunk_cols = total_cols.div_ceil(num_chunks);
    let chunk_elems = chunk_cols * rows;

    // Pass 1: independent prefix-XOR inside each chunk, returning each chunk's final column.
    let chunk_totals: Vec<Vec<Poly128>> = buf
        .par_chunks_mut(chunk_elems)
        .map(|chunk| {
            let cols = chunk.len() / rows;
            let u64s = bytemuck::cast_slice_mut::<u8, u64>(Poly128::as_bytes_mut(chunk));
            let stride = rows * 2;
            for c in 1..cols {
                let prev = (c - 1) * stride;
                let cur = c * stride;
                for i in 0..stride {
                    u64s[cur + i] ^= u64s[prev + i];
                }
            }
            chunk[(cols - 1) * rows..cols * rows].to_vec()
        })
        .collect();

    // Exclusive prefix-XOR over chunk totals (at most `num_chunks` columns).
    let mut carries: Vec<Vec<Poly128>> = Vec::with_capacity(chunk_totals.len());
    let mut running = Poly128::zero_vec(rows);
    for tot in &chunk_totals {
        carries.push(running.clone());
        xor_col_into(&mut running, tot);
    }

    // Pass 2: XOR carry into every column of chunk `idx >= 1` in parallel.
    buf.par_chunks_mut(chunk_elems)
        .enumerate()
        .skip(1)
        .for_each(|(idx, chunk)| {
            let carry = &carries[idx];
            for col in chunk.chunks_exact_mut(rows) {
                xor_col_into(col, carry);
            }
        });
}

/// Apply RAA permutation: `dst[:, j] = src[:, perm[j] & mask]` (or direct index if `mod_len == 0`).
pub fn raa_gather_columns(
    dst: &mut [Poly128],
    src: &[Poly128],
    rows: usize,
    perm: &[u32],
    src_col_mask: Option<usize>,
) {
    let total_cols = perm.len();
    assert_eq!(dst.len(), total_cols * rows);
    let chunk_cols = (total_cols / (rayon::current_num_threads() * 4).max(1)).max(64);
    dst.par_chunks_mut(chunk_cols * rows)
        .zip(perm.par_chunks(chunk_cols))
        .for_each(|(d_chunk, p_chunk)| {
            for (d_col, &p) in d_chunk.chunks_exact_mut(rows).zip(p_chunk.iter()) {
                let src_c = match src_col_mask {
                    Some(mask) => (p as usize) & mask,
                    None => p as usize,
                };
                let s_off = src_c * rows;
                d_col.copy_from_slice(&src[s_off..s_off + rows]);
            }
        });
}

impl MatrixCodeEncoder for BlazeRaaEncoder {
    fn scheme(&self) -> CodeScheme {
        CodeScheme::BlazeRaa
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn msg_cols(&self) -> usize {
        self.cols
    }

    fn codeword_cols(&self) -> usize {
        self.cols * Self::REPEAT
    }

    fn encode(&self, msg: &[Poly128]) -> EncodedBuf {
        assert_eq!(msg.len(), self.rows * self.cols);
        let rows = self.rows;
        let total_cols = self.cols * Self::REPEAT;
        let col_mask = self.cols - 1;
        let mut buf1 = Poly128::zero_vec(total_cols * rows);
        let mut buf2 = Poly128::zero_vec(total_cols * rows);

        // Fused Repeat(4x) + Permute(pi1), where repeated vector u1[t*k + j] = msg[j]
        // (equivalently index `p & (k - 1)`).
        raa_gather_columns(&mut buf1, msg, rows, &self.pi1, Some(col_mask));
        prefix_xor_columns_inplace(&mut buf1, rows);
        raa_gather_columns(&mut buf2, &buf1, rows, &self.pi2, None);
        prefix_xor_columns_inplace(&mut buf2, rows);
        EncodedBuf::Vec(buf2)
    }
}

// ============================================================================
// 5 & 6. Castor QA Code Algorithm 1 (rho = 1/2 and rho = 1/4)
// ============================================================================

pub struct CastorQaEncoder {
    rows: usize,
    cols: usize,
    inv_rate: usize,
    encoder: QaEncoder,
}

impl CastorQaEncoder {
    pub fn new(rows: usize, cols: usize, inv_rate: usize, seed: u64) -> Self {
        assert!(inv_rate == 2 || inv_rate == 4);
        let log_cols = cols.ilog2() as usize;
        let log_inv_rate = inv_rate.ilog2() as usize;
        let parity_blocks = inv_rate - 1;
        let mut rng = StdRng::seed_from_u64(seed ^ 0xCA57_0000 ^ (inv_rate as u64));
        let spectra: Vec<Poly128> = (0..parity_blocks * cols)
            .map(|_| {
                let mut v = Poly128::from_repr(rng.random::<u128>());
                while v == Poly128::ZERO {
                    v = Poly128::from_repr(rng.random::<u128>());
                }
                v
            })
            .collect();
        let encoder = QaEncoder::new(log_cols, log_inv_rate, spectra);
        Self {
            rows,
            cols,
            inv_rate,
            encoder,
        }
    }
}

impl MatrixCodeEncoder for CastorQaEncoder {
    fn scheme(&self) -> CodeScheme {
        if self.inv_rate == 2 {
            CodeScheme::CastorHalf
        } else {
            CodeScheme::CastorQuarter
        }
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn msg_cols(&self) -> usize {
        self.cols
    }

    fn codeword_cols(&self) -> usize {
        self.cols * self.inv_rate
    }

    fn encode(&self, msg: &[Poly128]) -> EncodedBuf {
        EncodedBuf::Aligned(self.encoder.encode_parity(msg, self.rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::random_poly128_vec;

    #[test]
    fn all_six_table3_encoders_are_linear_and_consistent() {
        let rows = 8;
        let cols = 128;
        let a = random_poly128_vec(rows * cols, 101);
        let b = random_poly128_vec(rows * cols, 202);
        let alpha = Poly128::from_repr(0x0123_4567_89ab_cdef_fedc_ba98_7654_3211);
        let ab: Vec<Poly128> = a.iter().zip(&b).map(|(&x, &y)| x + y).collect();
        let alpha_a: Vec<Poly128> = a.iter().map(|&x| alpha * x).collect();

        for scheme in CodeScheme::ALL {
            let enc = build_encoder(scheme, rows, cols, 777);
            let ea = enc.encode(&a);
            let eb = enc.encode(&b);
            let eab = enc.encode(&ab);
            let eaa = enc.encode(&alpha_a);
            let (ea, eb, eab, eaa) = (ea.as_ref(), eb.as_ref(), eab.as_ref(), eaa.as_ref());

            assert!(!ea.is_empty());
            assert!(
                ea.iter().any(|&v| v != Poly128::ZERO),
                "{:?} produced zero",
                scheme
            );
            for i in 0..ea.len() {
                assert_eq!(eab[i], ea[i] + eb[i], "additivity failed for {:?}", scheme);
                assert_eq!(eaa[i], alpha * ea[i], "homogeneity failed for {:?}", scheme);
            }
        }
    }

    #[test]
    fn ternary_qa_radix3_fft_inverse_is_exact_identity() {
        let rows = 4;
        let dim = 5;
        let cols = 3usize.pow(dim as u32); // 243
        let orig = random_poly128_vec(rows * cols, 999);
        let mut buf = orig.clone();
        radix3_axes_inplace(&mut buf, rows, cols, 0, dim, true);
        assert_ne!(buf, orig);
        radix3_axes_inplace(&mut buf, rows, cols, 0, dim, false);
        assert_eq!(buf, orig);
    }

    #[test]
    fn parallel_prefix_xor_matches_sequential() {
        let rows = 32;
        let cols = 9000;
        let orig = random_poly128_vec(rows * cols, 555);
        let mut seq = orig.clone();
        for c in 1..cols {
            for r in 0..rows {
                let prev = seq[(c - 1) * rows + r];
                seq[c * rows + r] += prev;
            }
        }
        let mut par = orig;
        prefix_xor_columns_inplace(&mut par, rows);
        assert_eq!(par, seq);
    }
}
