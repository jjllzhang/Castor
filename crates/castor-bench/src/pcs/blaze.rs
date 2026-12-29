//! Blaze `[BCF+25]` RAA code-switching multilinear PCS over `Poly128 = GF(2^128)`.
//!
//! Full, end-to-end verified implementation aligned with `[BCF+25]` (EUROCRYPT 2025):
//! - Outer matrix `h × k` (`h = 32`, `k = N / 32`) encoded via rate-1/4 packed RAA code
//!   (`Repeat(4x) -> Permute(pi1) -> PrefixXOR -> Permute(pi2) -> PrefixXOR`) and committed via
//!   domain-separated Merkle tree (`castor::protocols::merkle::MerkleTree<H>`, `BLAKE3` / `SHA-256`).
//! - Short-code RAA distance certification (`[BCF+25, §8]`): requires `k >= 2^20` (`N >= 2^25`);
//!   smaller scales return `N/A` (tests can bypass via `new_unchecked_for_test`).
//! - Online `Eval` & `Verify` (100-bit pure RBR, 0-bit PoW):
//!   1. Independent random row-folding weights `w_0..w_{h-1}` (`h` claimed row evaluations sent;
//!      verifier checks target eval and folds with `w`).
//!   2. Compute intermediate RAA vectors `u1 = Rep4(m*)`, `u2 = pi1(u1)`, `u3 = Acc(u2)`,
//!      `u4 = pi2(u3)`, `u5 = Acc(u4)` (each length `L = 4k`) and commit `(u1..u5)` in one batched
//!      binary BaseFold oracle (offline `(pi1, pi2)` committed in `Setup`).
//!   3. Sample `q_outer = 695` outer RAA column queries (100-bit RBR at Blaze's certified
//!      `delta / 2 = 0.095` UDR radius), open columns with pruned Merkle multiproof, absorb the
//!      folded column values into Fiat-Shamir, and run the sparse selector sumcheck on `u5`.
//!   4. Algebraic reductions verified in full:
//!      - Prefix-XOR accumulation sumcheck `u5 = Acc(u4)` via `GEQ(r5, ·)` -> `u4(r4)`,
//!      - Prefix-XOR accumulation sumcheck `u3 = Acc(u2)` via `GEQ(z3, ·)` -> `u2(r2)`,
//!      - HyperPlonk-style binary product-tree grand-product polynomials `(v0, v1, v2, v3)` committed
//!        in BaseFold + single batched degree-3 zerocheck over `2^{d-1}` proving `pi1(u1) = u2` and
//!        `pi2(u3) = u4`,
//!      - Schwartz-Zippel repetition check `u1(r_rep, s0, s1) = u1(r_rep, 0, 0)`.
//!   5. Sound 2-step batched binary BaseFold opening:
//!      - Step 5a: Multi-point -> single-point batched evaluation sumcheck over all 11 polynomials
//!        (`u1..u5`, `v0..v3`, `pi1, pi2`), reducing all claims to `e_0..e_10` at a single random
//!        point `r_sc`, absorbed into Fiat-Shamir BEFORE sampling batching weights `etas[0..11]`;
//!      - Step 5b: Single-polynomial BaseFold (interleaved sumcheck + rate-1/2 additive-RS FRI with
//!        `q_bf = 241` UDR queries, 0-bit PoW) on `F_comb = sum_b eta_b * f_b` at `r_sc`.

use std::time::Instant;

use castor::{
    Transcript,
    algebra::fields::{BinaryField, Poly128},
    hash::{Blake3Hash, HashSpec, Sha256Hash, TreeDomain},
    protocols::merkle::{self, Digest, MerkleTree, MultiOpening},
};
use flock_core::ntt::AdditiveNttF128;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;

use crate::{
    codes::{prefix_xor_columns_inplace, raa_gather_columns},
    common::{HashChoice, poly128_slice_as_f128_mut},
    pcs::{
        CastorInternalBreakdown, CommittedHandle, DensePcs, PcsBackendConfig, PcsProofBlob,
        PcsScheme, PcsSecurityAudit, PreparedWitness,
    },
};

const BLAZE_LOG_ROWS: usize = 5; // h = 32 rows (matches code benchmark and Castor)
const BLAZE_MIN_LOG_N: usize = 25; // k >= 2^20 => N >= 2^25 per [BCF+25, §8]
const BLAZE_CERTIFIED_HALF_DIST: f64 = 0.095; // delta = 0.19 => delta/2 = 0.095
const BASEFOLD_FOLD_ARITY: usize = 4; // coset bundling arity 2^4 = 16 for compact BaseFold proofs
const NUM_BF_POLYS: usize = 11; // 5 online (u1..u5) + 4 perm trees (v0..v3) + 2 offline (pi1, pi2)

fn blaze_outer_queries(target_bits: usize) -> usize {
    let per_q_bits = -(1.0 - BLAZE_CERTIFIED_HALF_DIST).log2();
    ((target_bits as f64) / per_q_bits).ceil() as usize
}

fn basefold_queries(target_bits: usize) -> usize {
    // Rate 1/2 additive RS unique decoding: per-query miss prob = 3/4.
    ((target_bits as f64) / (4.0f64 / 3.0).log2()).ceil() as usize
}

pub fn audit_blaze(log_n: usize, cfg: PcsBackendConfig) -> PcsSecurityAudit {
    let q_outer = blaze_outer_queries(cfg.target_security_bits);
    let q_bf = basefold_queries(cfg.target_security_bits);
    if log_n < BLAZE_MIN_LOG_N {
        return PcsSecurityAudit {
            scheme: PcsScheme::Blaze.id().to_string(),
            display_name: PcsScheme::Blaze.display_name().to_string(),
            hash: cfg.hash.as_str().to_string(),
            log_n,
            available: false,
            na_reason: Some(format!(
                "Blaze [BCF+25, §8] RAA short-code distance certificate requires N >= 2^{BLAZE_MIN_LOG_N} (k >= 2^{})",
                BLAZE_MIN_LOG_N - BLAZE_LOG_ROWS
            )),
            code_rate: "1/4".to_string(),
            rows: 1usize << BLAZE_LOG_ROWS,
            cols: 1usize << log_n.saturating_sub(BLAZE_LOG_ROWS),
            codeword_cols: 4usize << log_n.saturating_sub(BLAZE_LOG_ROWS),
            pow_bits: 0,
            target_bits: cfg.target_security_bits,
            achieved_rbr_bits: 0.0,
            setup_failure_bits: None,
            commit_ood_bits: None,
            commit_binding_list_size: "N/A".to_string(),
            soundness_regime: "RAA UDR (delta/2 = 0.095) + HyperPlonk perm + binary BaseFold (rate 1/2 UDR)"
                .to_string(),
            query_counts: vec![],
            notes: String::new(),
        };
    }
    let h = 1usize << BLAZE_LOG_ROWS;
    let log_k = log_n - BLAZE_LOG_ROWS;
    let k = 1usize << log_k;
    let achieved_outer = (q_outer as f64) * (-(1.0 - BLAZE_CERTIFIED_HALF_DIST).log2());
    let achieved_bf = (q_bf as f64) * (4.0f64 / 3.0).log2();
    // Rate-1/2 BaseFold linear-batching UDR proximity-gap round error `n_bf / |F| = 2^{log_k + 3} / 2^128`.
    let bf_batch_bits = 128.0 - ((log_k + 3) as f64);
    PcsSecurityAudit {
        scheme: PcsScheme::Blaze.id().to_string(),
        display_name: PcsScheme::Blaze.display_name().to_string(),
        hash: cfg.hash.as_str().to_string(),
        log_n,
        available: true,
        na_reason: None,
        code_rate: "1/4".to_string(),
        rows: h,
        cols: k,
        codeword_cols: 4 * k,
        pow_bits: 0,
        target_bits: cfg.target_security_bits,
        achieved_rbr_bits: achieved_outer.min(achieved_bf).min(bf_batch_bits),
        setup_failure_bits: Some(40.0), // [BCF+25, Thm 3.1] inverse-poly / asymptotic RAA distance failure
        commit_ood_bits: None,
        commit_binding_list_size: "1 (UDR assumption delta/2 = 0.095)".to_string(),
        soundness_regime:
            "RAA code-switching (delta=0.19, e/n=delta/2=0.095) + HyperPlonk grand-product + 2-step binary BaseFold (rate 1/2 UDR, 0-bit PoW)"
                .to_string(),
        query_counts: vec![q_outer, q_bf],
        notes: format!(
            "outer h={h}, k=2^{}, 4k=2^{}, q_outer={q_outer} ({achieved_outer:.2}b), inner BaseFold q_bf={q_bf} ({achieved_bf:.2}b), fold_arity={BASEFOLD_FOLD_ARITY}",
            log_n - BLAZE_LOG_ROWS,
            log_n - BLAZE_LOG_ROWS + 2
        ),
    }
}

// ============================================================================
// Multilinear, GEQ, Quadratic Sumcheck, and HyperPlonk Grand-Product Zerocheck
// ============================================================================

fn eq_table_p128(point: &[Poly128]) -> Vec<Poly128> {
    let n = 1usize << point.len();
    let mut w = Poly128::zero_vec(n);
    w[0] = Poly128::ONE;
    for (axis, &r) in point.iter().enumerate() {
        let half = 1usize << axis;
        let (lo, hi) = w[..2 * half].split_at_mut(half);
        if half >= 16384 {
            lo.par_chunks_mut(4096)
                .zip(hi.par_chunks_mut(4096))
                .for_each(|(lc, hc)| {
                    for (a, b) in lc.iter_mut().zip(hc.iter_mut()) {
                        let t = *a * r;
                        *b = t;
                        *a += t;
                    }
                });
        } else {
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let t = *a * r;
                *b = t;
                *a += t;
            }
        }
    }
    w
}

#[inline]
fn eq_eval_p128(a: &[Poly128], b: &[Poly128]) -> Poly128 {
    assert_eq!(a.len(), b.len());
    let mut prod = Poly128::ONE;
    for (&x, &y) in a.iter().zip(b.iter()) {
        prod *= Poly128::ONE + x + y;
    }
    prod
}

#[inline]
fn eq_eval_index_p128(point: &[Poly128], idx: usize) -> Poly128 {
    let mut prod = Poly128::ONE;
    for (bit, &r) in point.iter().enumerate() {
        if ((idx >> bit) & 1) == 0 {
            prod *= Poly128::ONE + r;
        } else {
            prod *= r;
        }
    }
    prod
}

/// Evaluate `GEQ(z, y) = sum_{x >= y in {0,1}^d} eq(z, x)` in `O(d)` ops (char 2, LSB-first).
#[inline]
fn geq_eval_p128(z: &[Poly128], y: &[Poly128]) -> Poly128 {
    assert_eq!(z.len(), y.len());
    let mut acc = Poly128::ONE;
    for (&zi, &yi) in z.iter().zip(y.iter()) {
        acc = zi * (Poly128::ONE + yi) + (Poly128::ONE + zi + yi) * acc;
    }
    acc
}

/// Table `w[y] = sum_{x >= y} eq(z, x)` for all `y in 0..2^d` (suffix sum of `eq(z, ·)`).
fn geq_table_p128(z: &[Poly128]) -> Vec<Poly128> {
    let mut eq = eq_table_p128(z);
    for i in (0..eq.len() - 1).rev() {
        let next = eq[i + 1];
        eq[i] += next;
    }
    eq
}

#[inline]
fn dot_par(a: &[Poly128], b: &[Poly128]) -> Poly128 {
    assert_eq!(a.len(), b.len());
    if a.len() >= 1 << 15 {
        a.par_chunks(1 << 13)
            .zip(b.par_chunks(1 << 13))
            .map(|(ac, bc)| {
                let mut acc = Poly128::ZERO;
                for (&x, &y) in ac.iter().zip(bc.iter()) {
                    acc += x * y;
                }
                acc
            })
            .reduce(|| Poly128::ZERO, |x, y| x + y)
    } else {
        let mut acc = Poly128::ZERO;
        for (&x, &y) in a.iter().zip(b.iter()) {
            acc += x * y;
        }
        acc
    }
}

fn eval_mle_par(poly: &[Poly128], point: &[Poly128]) -> Poly128 {
    let eq = eq_table_p128(point);
    dot_par(poly, &eq)
}

/// Evaluate `poly(0, r_tail)` and `poly(1, r_tail)` in a single pass given `eq_tail = eq(r_tail)`.
fn eval_mle_even_odd_par(poly: &[Poly128], eq_tail: &[Poly128]) -> (Poly128, Poly128) {
    let half = eq_tail.len();
    debug_assert_eq!(poly.len(), 2 * half);
    if half >= 1 << 14 {
        eq_tail
            .par_chunks(4096)
            .zip(poly.par_chunks(8192))
            .map(|(ec, pc)| {
                let mut s0 = Poly128::ZERO;
                let mut s1 = Poly128::ZERO;
                for (i, &w) in ec.iter().enumerate() {
                    s0 += w * pc[2 * i];
                    s1 += w * pc[2 * i + 1];
                }
                (s0, s1)
            })
            .reduce(
                || (Poly128::ZERO, Poly128::ZERO),
                |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1),
            )
    } else {
        let mut s0 = Poly128::ZERO;
        let mut s1 = Poly128::ZERO;
        for (i, &w) in eq_tail.iter().enumerate() {
            s0 += w * poly[2 * i];
            s1 += w * poly[2 * i + 1];
        }
        (s0, s1)
    }
}

#[inline]
fn fold_half_p128(cur: &[Poly128], r: Poly128) -> Vec<Poly128> {
    let half = cur.len() >> 1;
    let mut next = Poly128::zero_vec(half);
    if half >= 1 << 14 {
        next.par_chunks_mut(4096)
            .zip(cur.par_chunks(8192))
            .for_each(|(dst, src)| {
                for (i, d) in dst.iter_mut().enumerate() {
                    let a = src[2 * i];
                    let b = src[2 * i + 1];
                    *d = a + r * (a + b);
                }
            });
    } else {
        for i in 0..half {
            let a = cur[2 * i];
            let b = cur[2 * i + 1];
            next[i] = a + r * (a + b);
        }
    }
    next
}

/// Degree-2 sumcheck round message `(g(0), g(inf))` where `g(X) = g0 + g1*X + g2*X^2`
/// satisfies `g(0) + g(1) = claim`, so `g1 = claim + g2` (char 2), and
/// `g(r) = g0 + r * claim + (r + r^2) * g2`.
#[derive(Clone, Copy, Debug)]
struct QuadMsg {
    g0: Poly128,
    g2: Poly128,
}

impl QuadMsg {
    #[inline]
    fn eval(self, claim: Poly128, r: Poly128) -> Poly128 {
        self.g0 + r * claim + (r + r.square()) * self.g2
    }
}

/// Prove quadratic sumcheck `sum_x a[x] * b[x] = claim`, returning `(msgs, challenges, a_final, b_final)`.
fn prove_quad_sumcheck<H: HashSpec>(
    mut a: Vec<Poly128>,
    mut b: Vec<Poly128>,
    tr: &mut Transcript<H>,
    label: &'static [u8],
) -> (Vec<QuadMsg>, Vec<Poly128>, Poly128, Poly128) {
    assert_eq!(a.len(), b.len());
    let rounds = a.len().ilog2() as usize;
    let mut msgs = Vec::with_capacity(rounds);
    let mut challenges = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let half = a.len() >> 1;
        let (g0, g2) = if half >= 1 << 14 {
            a.par_chunks(8192)
                .zip(b.par_chunks(8192))
                .map(|(ac, bc)| {
                    let mut s0 = Poly128::ZERO;
                    let mut s2 = Poly128::ZERO;
                    for i in 0..(ac.len() >> 1) {
                        let a0 = ac[2 * i];
                        let a1 = ac[2 * i + 1];
                        let b0 = bc[2 * i];
                        let b1 = bc[2 * i + 1];
                        s0 += a0 * b0;
                        s2 += (a0 + a1) * (b0 + b1);
                    }
                    (s0, s2)
                })
                .reduce(
                    || (Poly128::ZERO, Poly128::ZERO),
                    |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                )
        } else {
            let mut s0 = Poly128::ZERO;
            let mut s2 = Poly128::ZERO;
            for i in 0..half {
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                s0 += a0 * b0;
                s2 += (a0 + a1) * (b0 + b1);
            }
            (s0, s2)
        };
        let msg = QuadMsg { g0, g2 };
        tr.absorb_fields(label, &[g0, g2]);
        let r = tr.field(label);
        msgs.push(msg);
        challenges.push(r);
        a = fold_half_p128(&a, r);
        b = fold_half_p128(&b, r);
    }
    (msgs, challenges, a[0], b[0])
}

fn verify_quad_sumcheck<H: HashSpec>(
    mut claim: Poly128,
    msgs: &[QuadMsg],
    tr: &mut Transcript<H>,
    label: &'static [u8],
) -> (Vec<Poly128>, Poly128) {
    let mut challenges = Vec::with_capacity(msgs.len());
    for &msg in msgs {
        tr.absorb_fields(label, &[msg.g0, msg.g2]);
        let r = tr.field(label);
        claim = msg.eval(claim, r);
        challenges.push(r);
    }
    (challenges, claim)
}

/// Degree-3 sumcheck message `(c0, c2, c3)` where `c1 = claim + c2 + c3` in characteristic 2.
#[derive(Clone, Copy, Debug)]
struct CubicMsg {
    c0: Poly128,
    c2: Poly128,
    c3: Poly128,
}

impl CubicMsg {
    /// Evaluate `c0 + c1*r + c2*r^2 + c3*r^3` where `c0 + (c0+c1+c2+c3) = claim => c1 = claim + c2 + c3`.
    #[inline]
    fn eval(self, claim: Poly128, r: Poly128) -> Poly128 {
        let c1 = claim + self.c2 + self.c3;
        self.c0 + r * (c1 + r * (self.c2 + r * self.c3))
    }
}

/// Build HyperPlonk `[CBBZ23, §3.3]` / `[BCF+25]` binary product-tree polynomial `v` of length
/// `n = 2^d` (`d >= 2`) in LSB-first indexing:
/// - Lower half (`x_{d-1} = 0`): `v[i] = leaves[2*i] * leaves[2*i + 1]` for `i in 0..2^{d-1}`,
/// - Upper half (`x_{d-1} = 1`): `v[2^{d-1} + i] = v[2*i] * v[2*i + 1]` for `i in 0..2^{d-1} - 1`,
///   and `v[n - 1] = 0` (so `v[n - 1] = v[n - 2] * v[n - 1]` holds identically with zero boundary
///   exceptions!).
///
/// The grand product `prod(leaves)` sits at `v[n - 2] = v(0, 1, 1, ..., 1)`.
fn build_hyperplonk_product_tree(leaves: &[Poly128]) -> (Vec<Poly128>, Poly128) {
    let n = leaves.len();
    assert!(n >= 4 && n.is_power_of_two());
    let half = n >> 1;
    let mut v = Poly128::zero_vec(n);

    // Layer 0 (lower half): v[i] = leaves[2*i] * leaves[2*i + 1].
    if half >= 1 << 14 {
        v[..half]
            .par_chunks_mut(4096)
            .zip(leaves.par_chunks(8192))
            .for_each(|(dc, sc)| {
                for (i, out) in dc.iter_mut().enumerate() {
                    *out = sc[2 * i] * sc[2 * i + 1];
                }
            });
    } else {
        for (i, out) in v[..half].iter_mut().enumerate() {
            *out = leaves[2 * i] * leaves[2 * i + 1];
        }
    }

    // Upper internal layers: each layer reads the previous contiguous layer slice in parallel.
    let mut src_off = 0usize;
    let mut src_len = half;
    let mut dst_off = half;
    while src_len >= 2 {
        let dst_len = src_len >> 1;
        let (head, tail) = v.split_at_mut(dst_off);
        let src = &head[src_off..src_off + src_len];
        let dst = &mut tail[..dst_len];
        if dst_len >= 1 << 14 {
            dst.par_chunks_mut(4096)
                .zip(src.par_chunks(8192))
                .for_each(|(dc, sc)| {
                    for (i, out) in dc.iter_mut().enumerate() {
                        *out = sc[2 * i] * sc[2 * i + 1];
                    }
                });
        } else {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = src[2 * i] * src[2 * i + 1];
            }
        }
        src_off = dst_off;
        dst_off += dst_len;
        src_len = dst_len;
    }
    debug_assert_eq!(dst_off, n - 1);
    debug_assert_eq!(v[n - 1], Poly128::ZERO);
    let grand_product = v[n - 2];
    (v, grand_product)
}

/// HyperPlonk `[CBBZ23]` / `[BCF+25]` batched grand-product permutation proof for 4 committed
/// product-tree polynomials `(v0, v1, v2, v3)` proving `pi1(u1) = u2` and `pi2(u3) = u4`.
#[derive(Clone, Debug)]
struct HyperPlonkPermProof {
    perm_root: Digest,
    /// Nonzero grand products `(P1 = prod(f0) = prod(f1), P2 = prod(f2) = prod(f3))`.
    grand_products: [Poly128; 2],
    /// Single degree-3 zerocheck over `d - 1` variables (`m = log2(4k) - 1` rounds).
    zc_msgs: Vec<CubicMsg>,
    /// Claimed evaluations of `v_0..v_3` at `(r_zc, 0)`, `(r_zc, 1)`, `(0, r_zc)`, `(1, r_zc)`.
    v_lo_evals: [Poly128; 4],
    v_hi_evals: [Poly128; 4],
    v_even_evals: [Poly128; 4],
    v_odd_evals: [Poly128; 4],
    /// Claimed evaluations of `(u1, u2, u3, u4, pi1, pi2)` at `(0, r_zc)` and `(1, r_zc)`.
    raw_even_evals: [Poly128; 6],
    raw_odd_evals: [Poly128; 6],
}

impl HyperPlonkPermProof {
    fn size_bytes(&self) -> usize {
        32 // perm_root
            + (2 + self.zc_msgs.len() * 3 + 16 + 12) * Poly128::NUM_BYTES
    }
}

/// Run the single `(d - 1)`-round batched degree-3 zerocheck proving that all 4 product-tree
/// polynomials `v_0..v_3` satisfy both:
///   `v_k(x', 0) + f_k(0, x') * f_k(1, x') = 0`  and
///   `v_k(x', 1) + v_k(0, x') * v_k(1, x') = 0`
/// for all `x' in {0, 1}^{d-1}`.
#[allow(clippy::too_many_arguments)]
fn prove_perm_zerocheck<H: HashSpec>(
    leaves: [Vec<Poly128>; 4],
    v_trees: [&[Poly128]; 4],
    raw_polys: [&[Poly128]; 6],
    perm_root: Digest,
    grand_products: [Poly128; 2],
    tr: &mut Transcript<H>,
) -> (HyperPlonkPermProof, Vec<Poly128>) {
    let n = v_trees[0].len();
    let half = n >> 1; // 2^{d-1}
    let m = half.ilog2() as usize; // d - 1 >= 1

    tr.absorb(b"perm-root", &perm_root);
    tr.absorb_fields(b"blaze-perm-roots", &grand_products);
    let z_perm: Vec<Poly128> = (0..m).map(|_| tr.field(b"blaze-perm-z")).collect();
    let betas: [Poly128; 8] = core::array::from_fn(|_| tr.field(b"blaze-perm-beta"));

    let mut eq = eq_table_p128(&z_perm);
    let mut zc_msgs = Vec::with_capacity(m);
    let mut r_zc = Vec::with_capacity(m);

    // Round 0: read directly from `v_trees` and `leaves` without materializing 24 half-size arrays.
    let q0 = half >> 1; // 2^{d-2}
    let (c0, c2, c3) = if q0 >= 1 << 13 {
        (0..q0)
            .into_par_iter()
            .fold(
                || (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO),
                |(mut a0, mut a2, mut a3), i| {
                    let e0 = eq[2 * i];
                    let de = e0 + eq[2 * i + 1];
                    let mut lin0 = Poly128::ZERO;
                    let mut lin1 = Poly128::ZERO;
                    let mut p0 = Poly128::ZERO;
                    let mut p1 = Poly128::ZERO;
                    let mut p2 = Poly128::ZERO;
                    for k in 0..4 {
                        let b_even = betas[2 * k];
                        let b_odd = betas[2 * k + 1];
                        let v = v_trees[k];
                        let f = &leaves[k];
                        lin0 += b_even * v[2 * i] + b_odd * v[half + 2 * i];
                        lin1 += b_even * v[2 * i + 1] + b_odd * v[half + 2 * i + 1];

                        let fe0 = f[4 * i];
                        let dfe = fe0 + f[4 * i + 2];
                        let fo0 = f[4 * i + 1];
                        let dfo = fo0 + f[4 * i + 3];
                        p0 += b_even * (fe0 * fo0);
                        p1 += b_even * (fe0 * dfo + dfe * fo0);
                        p2 += b_even * (dfe * dfo);

                        let ve0 = v[4 * i];
                        let dve = ve0 + v[4 * i + 2];
                        let vo0 = v[4 * i + 1];
                        let dvo = vo0 + v[4 * i + 3];
                        p0 += b_odd * (ve0 * vo0);
                        p1 += b_odd * (ve0 * dvo + dve * vo0);
                        p2 += b_odd * (dve * dvo);
                    }
                    let dlin = lin0 + lin1;
                    a0 += e0 * (lin0 + p0);
                    a2 += e0 * p2 + de * (dlin + p1);
                    a3 += de * p2;
                    (a0, a2, a3)
                },
            )
            .reduce(
                || (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO),
                |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2),
            )
    } else {
        let mut a0 = Poly128::ZERO;
        let mut a2 = Poly128::ZERO;
        let mut a3 = Poly128::ZERO;
        for i in 0..q0 {
            let e0 = eq[2 * i];
            let de = e0 + eq[2 * i + 1];
            let mut lin0 = Poly128::ZERO;
            let mut lin1 = Poly128::ZERO;
            let mut p0 = Poly128::ZERO;
            let mut p1 = Poly128::ZERO;
            let mut p2 = Poly128::ZERO;
            for k in 0..4 {
                let b_even = betas[2 * k];
                let b_odd = betas[2 * k + 1];
                let v = v_trees[k];
                let f = &leaves[k];
                lin0 += b_even * v[2 * i] + b_odd * v[half + 2 * i];
                lin1 += b_even * v[2 * i + 1] + b_odd * v[half + 2 * i + 1];

                let fe0 = f[4 * i];
                let dfe = fe0 + f[4 * i + 2];
                let fo0 = f[4 * i + 1];
                let dfo = fo0 + f[4 * i + 3];
                p0 += b_even * (fe0 * fo0);
                p1 += b_even * (fe0 * dfo + dfe * fo0);
                p2 += b_even * (dfe * dfo);

                let ve0 = v[4 * i];
                let dve = ve0 + v[4 * i + 2];
                let vo0 = v[4 * i + 1];
                let dvo = vo0 + v[4 * i + 3];
                p0 += b_odd * (ve0 * vo0);
                p1 += b_odd * (ve0 * dvo + dve * vo0);
                p2 += b_odd * (dve * dvo);
            }
            let dlin = lin0 + lin1;
            a0 += e0 * (lin0 + p0);
            a2 += e0 * p2 + de * (dlin + p1);
            a3 += de * p2;
        }
        (a0, a2, a3)
    };
    let msg0 = CubicMsg { c0, c2, c3 };
    tr.absorb_fields(b"blaze-perm-zc", &[c0, c2, c3]);
    let r0 = tr.field(b"blaze-perm-r");
    zc_msgs.push(msg0);
    r_zc.push(r0);

    // Fold Round 0 directly into length-`q0` vectors and drop `leaves` immediately to keep RSS low.
    eq = fold_half_p128(&eq, r0);
    let mut lin: Vec<Poly128> = if q0 >= 1 << 14 {
        (0..q0)
            .into_par_iter()
            .map(|i| {
                let mut l0 = Poly128::ZERO;
                let mut l1 = Poly128::ZERO;
                for k in 0..4 {
                    let b_even = betas[2 * k];
                    let b_odd = betas[2 * k + 1];
                    let v = v_trees[k];
                    l0 += b_even * v[2 * i] + b_odd * v[half + 2 * i];
                    l1 += b_even * v[2 * i + 1] + b_odd * v[half + 2 * i + 1];
                }
                l0 + r0 * (l0 + l1)
            })
            .collect()
    } else {
        (0..q0)
            .map(|i| {
                let mut l0 = Poly128::ZERO;
                let mut l1 = Poly128::ZERO;
                for k in 0..4 {
                    let b_even = betas[2 * k];
                    let b_odd = betas[2 * k + 1];
                    let v = v_trees[k];
                    l0 += b_even * v[2 * i] + b_odd * v[half + 2 * i];
                    l1 += b_even * v[2 * i + 1] + b_odd * v[half + 2 * i + 1];
                }
                l0 + r0 * (l0 + l1)
            })
            .collect()
    };

    let fold_even_odd = |src: &[Poly128], r: Poly128| -> (Vec<Poly128>, Vec<Poly128>) {
        let len = src.len() >> 2;
        let mut ev = Poly128::zero_vec(len);
        let mut od = Poly128::zero_vec(len);
        if len >= 1 << 14 {
            ev.par_chunks_mut(4096)
                .zip(od.par_chunks_mut(4096))
                .zip(src.par_chunks(16384))
                .for_each(|((ec, oc), sc)| {
                    for i in 0..ec.len() {
                        let e0 = sc[4 * i];
                        let e1 = sc[4 * i + 2];
                        let o0 = sc[4 * i + 1];
                        let o1 = sc[4 * i + 3];
                        ec[i] = e0 + r * (e0 + e1);
                        oc[i] = o0 + r * (o0 + o1);
                    }
                });
        } else {
            for i in 0..len {
                let e0 = src[4 * i];
                let e1 = src[4 * i + 2];
                let o0 = src[4 * i + 1];
                let o1 = src[4 * i + 3];
                ev[i] = e0 + r * (e0 + e1);
                od[i] = o0 + r * (o0 + o1);
            }
        }
        (ev, od)
    };

    let mut f_ev = Vec::with_capacity(4);
    let mut f_od = Vec::with_capacity(4);
    for leaf in leaves {
        let (ev, od) = fold_even_odd(&leaf, r0);
        drop(leaf);
        f_ev.push(ev);
        f_od.push(od);
    }
    let mut v_ev = Vec::with_capacity(4);
    let mut v_od = Vec::with_capacity(4);
    for v in v_trees {
        let (ev, od) = fold_even_odd(v, r0);
        v_ev.push(ev);
        v_od.push(od);
    }

    // Remaining rounds `1..m`.
    for _round in 1..m {
        let q = eq.len() >> 1;
        let (c0, c2, c3) = if q >= 1 << 13 {
            (0..q)
                .into_par_iter()
                .fold(
                    || (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO),
                    |(mut a0, mut a2, mut a3), i| {
                        let e0 = eq[2 * i];
                        let de = e0 + eq[2 * i + 1];
                        let l0 = lin[2 * i];
                        let dl = l0 + lin[2 * i + 1];
                        let mut p0 = Poly128::ZERO;
                        let mut p1 = Poly128::ZERO;
                        let mut p2 = Poly128::ZERO;
                        for k in 0..4 {
                            let b_even = betas[2 * k];
                            let b_odd = betas[2 * k + 1];

                            let fe0 = f_ev[k][2 * i];
                            let dfe = fe0 + f_ev[k][2 * i + 1];
                            let fo0 = f_od[k][2 * i];
                            let dfo = fo0 + f_od[k][2 * i + 1];
                            p0 += b_even * (fe0 * fo0);
                            p1 += b_even * (fe0 * dfo + dfe * fo0);
                            p2 += b_even * (dfe * dfo);

                            let ve0 = v_ev[k][2 * i];
                            let dve = ve0 + v_ev[k][2 * i + 1];
                            let vo0 = v_od[k][2 * i];
                            let dvo = vo0 + v_od[k][2 * i + 1];
                            p0 += b_odd * (ve0 * vo0);
                            p1 += b_odd * (ve0 * dvo + dve * vo0);
                            p2 += b_odd * (dve * dvo);
                        }
                        a0 += e0 * (l0 + p0);
                        a2 += e0 * p2 + de * (dl + p1);
                        a3 += de * p2;
                        (a0, a2, a3)
                    },
                )
                .reduce(
                    || (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO),
                    |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2),
                )
        } else {
            let mut a0 = Poly128::ZERO;
            let mut a2 = Poly128::ZERO;
            let mut a3 = Poly128::ZERO;
            for i in 0..q {
                let e0 = eq[2 * i];
                let de = e0 + eq[2 * i + 1];
                let l0 = lin[2 * i];
                let dl = l0 + lin[2 * i + 1];
                let mut p0 = Poly128::ZERO;
                let mut p1 = Poly128::ZERO;
                let mut p2 = Poly128::ZERO;
                for k in 0..4 {
                    let b_even = betas[2 * k];
                    let b_odd = betas[2 * k + 1];

                    let fe0 = f_ev[k][2 * i];
                    let dfe = fe0 + f_ev[k][2 * i + 1];
                    let fo0 = f_od[k][2 * i];
                    let dfo = fo0 + f_od[k][2 * i + 1];
                    p0 += b_even * (fe0 * fo0);
                    p1 += b_even * (fe0 * dfo + dfe * fo0);
                    p2 += b_even * (dfe * dfo);

                    let ve0 = v_ev[k][2 * i];
                    let dve = ve0 + v_ev[k][2 * i + 1];
                    let vo0 = v_od[k][2 * i];
                    let dvo = vo0 + v_od[k][2 * i + 1];
                    p0 += b_odd * (ve0 * vo0);
                    p1 += b_odd * (ve0 * dvo + dve * vo0);
                    p2 += b_odd * (dve * dvo);
                }
                a0 += e0 * (l0 + p0);
                a2 += e0 * p2 + de * (dl + p1);
                a3 += de * p2;
            }
            (a0, a2, a3)
        };
        let msg = CubicMsg { c0, c2, c3 };
        tr.absorb_fields(b"blaze-perm-zc", &[c0, c2, c3]);
        let r = tr.field(b"blaze-perm-r");
        zc_msgs.push(msg);
        r_zc.push(r);

        eq = fold_half_p128(&eq, r);
        lin = fold_half_p128(&lin, r);
        for k in 0..4 {
            f_ev[k] = fold_half_p128(&f_ev[k], r);
            f_od[k] = fold_half_p128(&f_od[k], r);
            v_ev[k] = fold_half_p128(&v_ev[k], r);
            v_od[k] = fold_half_p128(&v_od[k], r);
        }
    }

    let v_even_evals: [Poly128; 4] = core::array::from_fn(|k| v_ev[k][0]);
    let v_odd_evals: [Poly128; 4] = core::array::from_fn(|k| v_od[k][0]);
    let eq_rzc = eq_table_p128(&r_zc);
    let v_lo_evals: [Poly128; 4] =
        core::array::from_fn(|k| dot_par(&v_trees[k][..half], &eq_rzc));
    let v_hi_evals: [Poly128; 4] =
        core::array::from_fn(|k| dot_par(&v_trees[k][half..], &eq_rzc));
    let mut raw_even_evals = [Poly128::ZERO; 6];
    let mut raw_odd_evals = [Poly128::ZERO; 6];
    for idx in 0..6 {
        let (ev, od) = eval_mle_even_odd_par(raw_polys[idx], &eq_rzc);
        raw_even_evals[idx] = ev;
        raw_odd_evals[idx] = od;
    }

    tr.absorb_fields(b"blaze-perm-vlo", &v_lo_evals);
    tr.absorb_fields(b"blaze-perm-vhi", &v_hi_evals);
    tr.absorb_fields(b"blaze-perm-vev", &v_even_evals);
    tr.absorb_fields(b"blaze-perm-vod", &v_odd_evals);
    tr.absorb_fields(b"blaze-perm-rev", &raw_even_evals);
    tr.absorb_fields(b"blaze-perm-rod", &raw_odd_evals);

    (
        HyperPlonkPermProof {
            perm_root,
            grand_products,
            zc_msgs,
            v_lo_evals,
            v_hi_evals,
            v_even_evals,
            v_odd_evals,
            raw_even_evals,
            raw_odd_evals,
        },
        r_zc,
    )
}

fn verify_perm_zerocheck<H: HashSpec>(
    log_4k: usize,
    gamma1: Poly128,
    gamma2: Poly128,
    proof: &HyperPlonkPermProof,
    tr: &mut Transcript<H>,
) -> Result<Vec<Poly128>, String> {
    let m = log_4k - 1;
    if proof.zc_msgs.len() != m {
        return Err("Blaze perm zerocheck round count mismatch".to_string());
    }
    if proof.grand_products[0] == Poly128::ZERO || proof.grand_products[1] == Poly128::ZERO {
        return Err("Blaze perm grand product must be nonzero".to_string());
    }
    tr.absorb(b"perm-root", &proof.perm_root);
    tr.absorb_fields(b"blaze-perm-roots", &proof.grand_products);
    let z_perm: Vec<Poly128> = (0..m).map(|_| tr.field(b"blaze-perm-z")).collect();
    let betas: [Poly128; 8] = core::array::from_fn(|_| tr.field(b"blaze-perm-beta"));

    let mut claim = Poly128::ZERO;
    let mut r_zc = Vec::with_capacity(m);
    for &msg in &proof.zc_msgs {
        tr.absorb_fields(b"blaze-perm-zc", &[msg.c0, msg.c2, msg.c3]);
        let r = tr.field(b"blaze-perm-r");
        claim = msg.eval(claim, r);
        r_zc.push(r);
    }

    tr.absorb_fields(b"blaze-perm-vlo", &proof.v_lo_evals);
    tr.absorb_fields(b"blaze-perm-vhi", &proof.v_hi_evals);
    tr.absorb_fields(b"blaze-perm-vev", &proof.v_even_evals);
    tr.absorb_fields(b"blaze-perm-vod", &proof.v_odd_evals);
    tr.absorb_fields(b"blaze-perm-rev", &proof.raw_even_evals);
    tr.absorb_fields(b"blaze-perm-rod", &proof.raw_odd_evals);

    // Evaluate identity MLE at `(0, r_zc)` and `(1, r_zc)` in O(log 4k).
    let mut id_even = Poly128::ZERO;
    for (j, &rj) in r_zc.iter().enumerate() {
        id_even += Poly128::from_repr(1u128 << (j + 1)) * rj;
    }
    let id_odd = Poly128::ONE + id_even;

    let re = proof.raw_even_evals;
    let ro = proof.raw_odd_evals;
    let f_ev = [
        re[0] + gamma1 * id_even + gamma2,
        re[1] + gamma1 * re[4] + gamma2,
        re[2] + gamma1 * id_even + gamma2,
        re[3] + gamma1 * re[5] + gamma2,
    ];
    let f_od = [
        ro[0] + gamma1 * id_odd + gamma2,
        ro[1] + gamma1 * ro[4] + gamma2,
        ro[2] + gamma1 * id_odd + gamma2,
        ro[3] + gamma1 * ro[5] + gamma2,
    ];

    let mut inner = Poly128::ZERO;
    for k in 0..4 {
        let c_lo = proof.v_lo_evals[k] + f_ev[k] * f_od[k];
        let c_hi = proof.v_hi_evals[k] + proof.v_even_evals[k] * proof.v_odd_evals[k];
        inner += betas[2 * k] * c_lo + betas[2 * k + 1] * c_hi;
    }
    if eq_eval_p128(&z_perm, &r_zc) * inner != claim {
        return Err("Blaze HyperPlonk permutation zerocheck final mismatch".to_string());
    }
    Ok(r_zc)
}

// ============================================================================
// Sound 2-Step Batched Binary Additive-RS BaseFold Inner PCS (rate 1/2, UDR)
// ============================================================================

/// One binary BaseFold commitment to `width` multilinear polynomials of length `2^d`, stored as an
/// interleaved rate-1/2 additive RS codeword (`2^{d+1}` positions × `width` elements) and Merkle tree.
struct BaseFoldOracle<H: HashSpec> {
    log_msg_len: usize,
    codeword: Vec<Poly128>, // len = (2 << log_msg_len) * width
    tree: MerkleTree<H>,
}

impl<H: HashSpec> BaseFoldOracle<H> {
    fn commit(polys: &[&[Poly128]], ntt: &AdditiveNttF128, domain: TreeDomain) -> Self {
        let width = polys.len();
        let msg_len = polys[0].len();
        let log_msg_len = msg_len.ilog2() as usize;
        let half_elems = msg_len * width;
        let mut codeword = Poly128::zero_vec(half_elems * 2);
        {
            let (first_half, second_half) = codeword.split_at_mut(half_elems);
            first_half
                .par_chunks_mut(width * 1024)
                .zip(second_half.par_chunks_mut(width * 1024))
                .enumerate()
                .for_each(|(chunk_idx, (d0, d1))| {
                    let pos_base = chunk_idx * 1024;
                    let count = d0.len() / width;
                    for local in 0..count {
                        let pos = pos_base + local;
                        for (lane, p) in polys.iter().enumerate() {
                            let v = p[pos];
                            d0[local * width + lane] = v;
                            d1[local * width + lane] = v;
                        }
                    }
                });
        }
        ntt.forward_transform_interleaved_from_layer(
            poly128_slice_as_f128_mut(&mut codeword),
            width,
            1,
        );
        let arities = basefold_arity_schedule(log_msg_len);
        let coset = 1usize << arities.first().copied().unwrap_or(0);
        let leaf_width = width * coset;
        let tree = MerkleTree::<H>::new(&codeword, leaf_width, domain);
        Self {
            log_msg_len,
            codeword,
            tree,
        }
    }

    fn root(&self) -> Digest {
        self.tree.root()
    }
}

/// One additive-RS FRI fold round on codeword `cw` (length `2^{layer+1}`) at challenge `r`,
/// unfolding layer `layer` of `AdditiveNttF128`:
///   `b = y0 + y1`, `a = y0 + t * b`, `y' = a + r * (a + b)`
fn fri_fold_one_round(
    cw: &[Poly128],
    ntt: &AdditiveNttF128,
    layer: usize,
    r: Poly128,
) -> Vec<Poly128> {
    let half = cw.len() >> 1;
    let mut next = Poly128::zero_vec(half);
    if half >= 1 << 13 {
        next.par_chunks_mut(2048)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let base = chunk_idx * 2048;
                for (i, out) in dst.iter_mut().enumerate() {
                    let j = base + i;
                    let y0 = cw[2 * j];
                    let y1 = cw[2 * j + 1];
                    let b = y0 + y1;
                    let tw = ntt.twiddle(layer, j);
                    let t = Poly128::from_lo_hi(tw.lo, tw.hi);
                    let a = y0 + t * b;
                    *out = a + r * (a + b);
                }
            });
    } else {
        for j in 0..half {
            let y0 = cw[2 * j];
            let y1 = cw[2 * j + 1];
            let b = y0 + y1;
            let tw = ntt.twiddle(layer, j);
            let t = Poly128::from_lo_hi(tw.lo, tw.hi);
            let a = y0 + t * b;
            next[j] = a + r * (a + b);
        }
    }
    next
}

/// Fold a coset of `2^arity` adjacent elements across `arity` consecutive challenges.
#[inline]
fn fri_fold_coset(
    coset: &[Poly128],
    coset_idx: usize,
    ntt: &AdditiveNttF128,
    start_layer: usize,
    challenges: &[Poly128],
) -> Poly128 {
    let mut cur = coset.to_vec();
    let arity = challenges.len();
    for (step, &r) in challenges.iter().enumerate() {
        let layer = start_layer - step;
        let half = cur.len() >> 1;
        let base_j = coset_idx << (arity - 1 - step);
        for i in 0..half {
            let y0 = cur[2 * i];
            let y1 = cur[2 * i + 1];
            let b = y0 + y1;
            let tw = ntt.twiddle(layer, base_j + i);
            let t = Poly128::from_lo_hi(tw.lo, tw.hi);
            let a = y0 + t * b;
            cur[i] = a + r * (a + b);
        }
        cur.truncate(half);
    }
    cur[0]
}

#[derive(Clone, Debug)]
struct BaseFoldProof {
    /// Step 5a: multi-point -> single-point batched evaluation sumcheck (`d` rounds).
    batch_sc_msgs: Vec<QuadMsg>,
    /// Claimed evaluations of all 11 polynomials at the common point `r_sc`, absorbed BEFORE `etas`.
    evals_at_rsc: [Poly128; NUM_BF_POLYS],
    /// Step 5b: single-polynomial BaseFold interleaved sumcheck (`d` rounds) on `F_comb`.
    bf_sc_msgs: Vec<QuadMsg>,
    fri_roots: Vec<Digest>,
    /// Single final evaluation `F_comb(r_bf)` checked against BOTH `bf_sc_claim` and `terminal_codeword`.
    final_comb_eval: Poly128,
    terminal_codeword: Vec<Poly128>,
    online_open: MultiOpening<Poly128>,
    perm_open: MultiOpening<Poly128>,
    offline_open: MultiOpening<Poly128>,
    fri_layer_opens: Vec<MultiOpening<Poly128>>,
}

impl BaseFoldProof {
    fn size_bytes(&self) -> usize {
        let mut bytes = (self.batch_sc_msgs.len() + self.bf_sc_msgs.len()) * 2 * Poly128::NUM_BYTES
            + self.fri_roots.len() * 32
            + (NUM_BF_POLYS + 1) * Poly128::NUM_BYTES
            + self.terminal_codeword.len() * Poly128::NUM_BYTES
            + self.online_open.values_bytes()
            + self.online_open.authentication_bytes()
            + self.perm_open.values_bytes()
            + self.perm_open.authentication_bytes()
            + self.offline_open.values_bytes()
            + self.offline_open.authentication_bytes();
        for op in &self.fri_layer_opens {
            bytes += op.values_bytes() + op.authentication_bytes();
        }
        bytes
    }
}

/// Schedule of FRI coset-bundling arities for a `log_msg_len`-variable BaseFold (rate 1/2),
/// terminating once the codeword length reaches `<= 2 << term_target`.
fn basefold_arity_schedule(log_msg_len: usize) -> Vec<usize> {
    let mut arities = Vec::new();
    let mut rem = log_msg_len;
    let term_target = if log_msg_len <= 8 { 2 } else { 6 };
    while rem > term_target {
        let step = BASEFOLD_FOLD_ARITY.min(rem - term_target).max(1);
        arities.push(step);
        rem -= step;
    }
    arities
}

/// Claim on one of the 11 BaseFold polynomials (`0..5` online, `5..9` perm, `9..11` offline).
#[derive(Clone, Debug)]
struct BaseFoldClaim {
    poly_idx: usize,
    point: Vec<Poly128>,
    value: Poly128,
}

#[allow(clippy::too_many_arguments)]
fn basefold_prove<H: HashSpec>(
    all_polys: [&[Poly128]; NUM_BF_POLYS],
    online_oracle: &BaseFoldOracle<H>,
    perm_oracle: &BaseFoldOracle<H>,
    offline_oracle: &BaseFoldOracle<H>,
    claims: &[BaseFoldClaim],
    ntt: &AdditiveNttF128,
    q_bf: usize,
    tr: &mut Transcript<H>,
) -> BaseFoldProof {
    let d = online_oracle.log_msg_len;
    let msg_len = 1usize << d;
    let cw_len = msg_len * 2;
    let arities = basefold_arity_schedule(d);

    // ------------------------------------------------------------------------
    // Step 5a: Multi-point -> Single-point batched evaluation sumcheck.
    // ------------------------------------------------------------------------
    let gammas: Vec<Poly128> = (0..claims.len()).map(|_| tr.field(b"bf-gamma")).collect();

    // Group claims by distinct evaluation point so each `eq(point, ·)` table is built once.
    let mut distinct_points: Vec<(&[Poly128], Vec<(usize, Poly128)>)> = Vec::new();
    for (c, &g) in claims.iter().zip(gammas.iter()) {
        if let Some((_, list)) = distinct_points
            .iter_mut()
            .find(|(pt, _)| *pt == c.point.as_slice())
        {
            list.push((c.poly_idx, g));
        } else {
            distinct_points.push((c.point.as_slice(), vec![(c.poly_idx, g)]));
        }
    }

    let mut weights: Vec<Vec<Poly128>> = (0..NUM_BF_POLYS)
        .map(|_| Poly128::zero_vec(msg_len))
        .collect();
    for (pt, terms) in &distinct_points {
        let eq = eq_table_p128(pt);
        for &(poly_idx, g) in terms {
            let w = &mut weights[poly_idx];
            if msg_len >= 1 << 14 {
                w.par_chunks_mut(4096)
                    .zip(eq.par_chunks(4096))
                    .for_each(|(wc, ec)| {
                        for (dst, &src) in wc.iter_mut().zip(ec.iter()) {
                            *dst += g * src;
                        }
                    });
            } else {
                for (dst, &src) in w.iter_mut().zip(eq.iter()) {
                    *dst += g * src;
                }
            }
        }
    }

    // Round 0 reads directly from borrowed `all_polys` to avoid cloning 11 full-length vectors.
    let mut batch_sc_msgs = Vec::with_capacity(d);
    let mut r_sc = Vec::with_capacity(d);
    let half0 = msg_len >> 1;
    let (g0_0, g2_0) = if half0 >= 1 << 13 {
        (0..half0)
            .into_par_iter()
            .fold(
                || (Poly128::ZERO, Poly128::ZERO),
                |(mut s0, mut s2), i| {
                    for b in 0..NUM_BF_POLYS {
                        let w0 = weights[b][2 * i];
                        let w1 = weights[b][2 * i + 1];
                        let f0 = all_polys[b][2 * i];
                        let f1 = all_polys[b][2 * i + 1];
                        s0 += w0 * f0;
                        s2 += (w0 + w1) * (f0 + f1);
                    }
                    (s0, s2)
                },
            )
            .reduce(
                || (Poly128::ZERO, Poly128::ZERO),
                |x, y| (x.0 + y.0, x.1 + y.1),
            )
    } else {
        let mut s0 = Poly128::ZERO;
        let mut s2 = Poly128::ZERO;
        for i in 0..half0 {
            for b in 0..NUM_BF_POLYS {
                let w0 = weights[b][2 * i];
                let w1 = weights[b][2 * i + 1];
                let f0 = all_polys[b][2 * i];
                let f1 = all_polys[b][2 * i + 1];
                s0 += w0 * f0;
                s2 += (w0 + w1) * (f0 + f1);
            }
        }
        (s0, s2)
    };
    tr.absorb_fields(b"bf-batch-sc", &[g0_0, g2_0]);
    let r0 = tr.field(b"bf-batch-r");
    batch_sc_msgs.push(QuadMsg { g0: g0_0, g2: g2_0 });
    r_sc.push(r0);

    let mut polys_cur: Vec<Vec<Poly128>> = all_polys
        .iter()
        .map(|p| fold_half_p128(p, r0))
        .collect();
    for w in &mut weights {
        *w = fold_half_p128(w, r0);
    }

    for _round in 1..d {
        let half = polys_cur[0].len() >> 1;
        let (g0, g2) = if half >= 1 << 13 {
            (0..half)
                .into_par_iter()
                .fold(
                    || (Poly128::ZERO, Poly128::ZERO),
                    |(mut s0, mut s2), i| {
                        for b in 0..NUM_BF_POLYS {
                            let w0 = weights[b][2 * i];
                            let w1 = weights[b][2 * i + 1];
                            let f0 = polys_cur[b][2 * i];
                            let f1 = polys_cur[b][2 * i + 1];
                            s0 += w0 * f0;
                            s2 += (w0 + w1) * (f0 + f1);
                        }
                        (s0, s2)
                    },
                )
                .reduce(
                    || (Poly128::ZERO, Poly128::ZERO),
                    |x, y| (x.0 + y.0, x.1 + y.1),
                )
        } else {
            let mut s0 = Poly128::ZERO;
            let mut s2 = Poly128::ZERO;
            for i in 0..half {
                for b in 0..NUM_BF_POLYS {
                    let w0 = weights[b][2 * i];
                    let w1 = weights[b][2 * i + 1];
                    let f0 = polys_cur[b][2 * i];
                    let f1 = polys_cur[b][2 * i + 1];
                    s0 += w0 * f0;
                    s2 += (w0 + w1) * (f0 + f1);
                }
            }
            (s0, s2)
        };
        tr.absorb_fields(b"bf-batch-sc", &[g0, g2]);
        let r = tr.field(b"bf-batch-r");
        batch_sc_msgs.push(QuadMsg { g0, g2 });
        r_sc.push(r);
        for b in 0..NUM_BF_POLYS {
            weights[b] = fold_half_p128(&weights[b], r);
            polys_cur[b] = fold_half_p128(&polys_cur[b], r);
        }
    }

    let evals_at_rsc: [Poly128; NUM_BF_POLYS] = core::array::from_fn(|b| polys_cur[b][0]);
    drop(weights);
    drop(polys_cur);
    // CRITICAL SOUNDNESS: fix `evals_at_rsc` in Fiat-Shamir BEFORE sampling `etas`!
    tr.absorb_fields(b"bf-evals-rsc", &evals_at_rsc);

    // ------------------------------------------------------------------------
    // Step 5b: Single-polynomial BaseFold on `F_comb = sum_b eta_b * f_b` at `r_sc`.
    // ------------------------------------------------------------------------
    let etas: [Poly128; NUM_BF_POLYS] = core::array::from_fn(|_| tr.field(b"bf-eta"));

    let mut f_comb = Poly128::zero_vec(msg_len);
    f_comb
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(chunk_idx, dst)| {
            let base = chunk_idx * 4096;
            for (i, out) in dst.iter_mut().enumerate() {
                let idx = base + i;
                let mut acc = Poly128::ZERO;
                for b in 0..NUM_BF_POLYS {
                    acc += etas[b] * all_polys[b][idx];
                }
                *out = acc;
            }
        });
    let mut w_comb = eq_table_p128(&r_sc);

    let mut cw = Poly128::zero_vec(cw_len);
    cw.par_chunks_mut(2048)
        .enumerate()
        .for_each(|(chunk_idx, dst)| {
            let base = chunk_idx * 2048;
            for (i, out) in dst.iter_mut().enumerate() {
                let pos = base + i;
                let mut acc = Poly128::ZERO;
                let on_off = pos * 5;
                for l in 0..5 {
                    acc += etas[l] * online_oracle.codeword[on_off + l];
                }
                let perm_off = pos * 4;
                for l in 0..4 {
                    acc += etas[5 + l] * perm_oracle.codeword[perm_off + l];
                }
                let off_off = pos * 2;
                for l in 0..2 {
                    acc += etas[9 + l] * offline_oracle.codeword[off_off + l];
                }
                *out = acc;
            }
        });

    let mut bf_sc_msgs = Vec::with_capacity(d);
    let mut fri_trees: Vec<(Vec<Poly128>, MerkleTree<H>, usize)> = Vec::new();
    let mut fri_roots = Vec::new();

    let mut round = 0usize;
    for (stage_idx, &arity) in arities.iter().enumerate() {
        for _ in 0..arity {
            let half = f_comb.len() >> 1;
            let (g0, g2) = if half >= 1 << 14 {
                w_comb
                    .par_chunks(8192)
                    .zip(f_comb.par_chunks(8192))
                    .map(|(wc, fc)| {
                        let mut s0 = Poly128::ZERO;
                        let mut s2 = Poly128::ZERO;
                        for i in 0..(wc.len() >> 1) {
                            let w0 = wc[2 * i];
                            let w1 = wc[2 * i + 1];
                            let f0 = fc[2 * i];
                            let f1 = fc[2 * i + 1];
                            s0 += w0 * f0;
                            s2 += (w0 + w1) * (f0 + f1);
                        }
                        (s0, s2)
                    })
                    .reduce(
                        || (Poly128::ZERO, Poly128::ZERO),
                        |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
                    )
            } else {
                let mut s0 = Poly128::ZERO;
                let mut s2 = Poly128::ZERO;
                for i in 0..half {
                    let w0 = w_comb[2 * i];
                    let w1 = w_comb[2 * i + 1];
                    let f0 = f_comb[2 * i];
                    let f1 = f_comb[2 * i + 1];
                    s0 += w0 * f0;
                    s2 += (w0 + w1) * (f0 + f1);
                }
                (s0, s2)
            };
            tr.absorb_fields(b"bf-sc", &[g0, g2]);
            let r = tr.field(b"bf-r");
            bf_sc_msgs.push(QuadMsg { g0, g2 });

            w_comb = fold_half_p128(&w_comb, r);
            f_comb = fold_half_p128(&f_comb, r);
            cw = fri_fold_one_round(&cw, ntt, d - round, r);
            round += 1;
        }
        if stage_idx + 1 < arities.len() {
            let next_arity = arities[stage_idx + 1];
            let leaf_w = 1usize << next_arity;
            let dom = TreeDomain::inner_dynamic(2 + stage_idx, Poly128::NUM_BYTES, leaf_w);
            let tree = MerkleTree::<H>::new(&cw, leaf_w, dom);
            let root = tree.root();
            tr.absorb(b"bf-fri-root", &root);
            fri_roots.push(root);
            fri_trees.push((cw.clone(), tree, leaf_w));
        }
    }

    let terminal_codeword = cw;
    tr.absorb_fields(b"bf-term", &terminal_codeword);
    while round < d {
        let half = f_comb.len() >> 1;
        let mut s0 = Poly128::ZERO;
        let mut s2 = Poly128::ZERO;
        for i in 0..half {
            let w0 = w_comb[2 * i];
            let w1 = w_comb[2 * i + 1];
            let f0 = f_comb[2 * i];
            let f1 = f_comb[2 * i + 1];
            s0 += w0 * f0;
            s2 += (w0 + w1) * (f0 + f1);
        }
        tr.absorb_fields(b"bf-sc", &[s0, s2]);
        let r = tr.field(b"bf-r");
        bf_sc_msgs.push(QuadMsg { g0: s0, g2: s2 });
        w_comb = fold_half_p128(&w_comb, r);
        f_comb = fold_half_p128(&f_comb, r);
        round += 1;
    }

    let final_comb_eval = f_comb[0];
    tr.absorb_fields(b"bf-final-eval", &[final_comb_eval]);

    // Query phase: sample `q_bf` initial coset indices in `0 .. (cw_len / 2^arities[0])`.
    let coset0 = 1usize << arities[0];
    let num_cosets0 = cw_len / coset0;
    let raw_queries = tr.columns_with_replacement(b"bf-queries", q_bf, num_cosets0);
    let mut q0 = raw_queries;
    q0.sort_unstable();
    q0.dedup();

    let online_open = online_oracle
        .tree
        .open(&online_oracle.codeword, 5 * coset0, &q0, 0);
    let perm_open = perm_oracle
        .tree
        .open(&perm_oracle.codeword, 4 * coset0, &q0, 0);
    let offline_open = offline_oracle
        .tree
        .open(&offline_oracle.codeword, 2 * coset0, &q0, 0);

    let mut fri_layer_opens = Vec::with_capacity(fri_trees.len());
    let mut cur_q = q0;
    for (stage_idx, (layer_cw, tree, leaf_w)) in fri_trees.iter().enumerate() {
        let shift = arities[stage_idx + 1];
        let mut next_q: Vec<usize> = cur_q.iter().map(|&idx| idx >> shift).collect();
        next_q.sort_unstable();
        next_q.dedup();
        let op = tree.open(layer_cw, *leaf_w, &next_q, 0);
        fri_layer_opens.push(op);
        cur_q = next_q;
    }

    BaseFoldProof {
        batch_sc_msgs,
        evals_at_rsc,
        bf_sc_msgs,
        fri_roots,
        final_comb_eval,
        terminal_codeword,
        online_open,
        perm_open,
        offline_open,
        fri_layer_opens,
    }
}

#[allow(clippy::too_many_arguments)]
fn basefold_verify<H: HashSpec>(
    log_msg_len: usize,
    online_root: Digest,
    perm_root: Digest,
    offline_root: Digest,
    online_domain: TreeDomain,
    perm_domain: TreeDomain,
    offline_domain: TreeDomain,
    claims: &[BaseFoldClaim],
    proof: &BaseFoldProof,
    ntt: &AdditiveNttF128,
    q_bf: usize,
    tr: &mut Transcript<H>,
) -> Result<(), String> {
    let d = log_msg_len;
    let cw_len = 2usize << d;
    let arities = basefold_arity_schedule(d);
    if proof.batch_sc_msgs.len() != d || proof.bf_sc_msgs.len() != d {
        return Err("BaseFold proof malformed".to_string());
    }
    if proof.fri_roots.len() + 1 != arities.len()
        || proof.fri_layer_opens.len() != proof.fri_roots.len()
    {
        return Err("BaseFold FRI layer count mismatch".to_string());
    }

    // ------------------------------------------------------------------------
    // Step 5a: Verify multi-point -> single-point batched evaluation sumcheck.
    // ------------------------------------------------------------------------
    let gammas: Vec<Poly128> = (0..claims.len()).map(|_| tr.field(b"bf-gamma")).collect();
    let mut batch_claim = Poly128::ZERO;
    for (c, &g) in claims.iter().zip(gammas.iter()) {
        batch_claim += g * c.value;
    }
    let mut r_sc = Vec::with_capacity(d);
    for &msg in &proof.batch_sc_msgs {
        tr.absorb_fields(b"bf-batch-sc", &[msg.g0, msg.g2]);
        let r = tr.field(b"bf-batch-r");
        batch_claim = msg.eval(batch_claim, r);
        r_sc.push(r);
    }
    tr.absorb_fields(b"bf-evals-rsc", &proof.evals_at_rsc);

    let mut expected_batch = Poly128::ZERO;
    for (c, &g) in claims.iter().zip(gammas.iter()) {
        expected_batch += g * eq_eval_p128(&c.point, &r_sc) * proof.evals_at_rsc[c.poly_idx];
    }
    if expected_batch != batch_claim {
        return Err("BaseFold Step 5a batched sumcheck final mismatch".to_string());
    }

    // ------------------------------------------------------------------------
    // Step 5b: Verify single-polynomial BaseFold on `F_comb` at `r_sc`.
    // ------------------------------------------------------------------------
    let etas: [Poly128; NUM_BF_POLYS] = core::array::from_fn(|_| tr.field(b"bf-eta"));
    let mut bf_sc_claim = Poly128::ZERO;
    for (eta, &e) in etas.iter().zip(proof.evals_at_rsc.iter()) {
        bf_sc_claim += *eta * e;
    }

    let mut r_bf = Vec::with_capacity(d);
    let mut round = 0usize;
    for (stage_idx, &arity) in arities.iter().enumerate() {
        for _ in 0..arity {
            let msg = proof.bf_sc_msgs[round];
            tr.absorb_fields(b"bf-sc", &[msg.g0, msg.g2]);
            let r = tr.field(b"bf-r");
            bf_sc_claim = msg.eval(bf_sc_claim, r);
            r_bf.push(r);
            round += 1;
        }
        if stage_idx + 1 < arities.len() {
            tr.absorb(b"bf-fri-root", &proof.fri_roots[stage_idx]);
        }
    }

    let term_dim_bits = d - round;
    let expected_term_len = 2usize << term_dim_bits;
    if proof.terminal_codeword.len() != expected_term_len {
        return Err("BaseFold terminal codeword length mismatch".to_string());
    }
    tr.absorb_fields(b"bf-term", &proof.terminal_codeword);

    while round < d {
        let msg = proof.bf_sc_msgs[round];
        tr.absorb_fields(b"bf-sc", &[msg.g0, msg.g2]);
        let r = tr.field(b"bf-r");
        bf_sc_claim = msg.eval(bf_sc_claim, r);
        r_bf.push(r);
        round += 1;
    }

    tr.absorb_fields(b"bf-final-eval", &[proof.final_comb_eval]);

    // 1. Check single scalar `final_comb_eval` against Step 5b sumcheck claim.
    if eq_eval_p128(&r_sc, &r_bf) * proof.final_comb_eval != bf_sc_claim {
        return Err("BaseFold Step 5b sumcheck final claim mismatch".to_string());
    }

    // 2. Check terminal codeword is a valid rate-1/2 additive RS codeword AND evaluates to `final_comb_eval`.
    let mut term_coeffs = proof.terminal_codeword.clone();
    let term_len = term_coeffs.len();
    for layer in (0..=term_dim_bits).rev() {
        let block_size = term_len >> layer;
        let half = block_size >> 1;
        let num_blocks = 1usize << layer;
        for b in 0..num_blocks {
            let tw = ntt.twiddle(layer, b);
            let t = Poly128::from_lo_hi(tw.lo, tw.hi);
            let base = b * block_size;
            for i in 0..half {
                let u_p = term_coeffs[base + i];
                let v_p = term_coeffs[base + half + i];
                let v = u_p + v_p;
                let u = u_p + t * v;
                term_coeffs[base + i] = u;
                term_coeffs[base + half + i] = v;
            }
        }
    }
    let term_msg_len = 1usize << term_dim_bits;
    if term_coeffs[term_msg_len..]
        .iter()
        .any(|&v| v != Poly128::ZERO)
    {
        return Err("BaseFold terminal codeword is not low-degree".to_string());
    }
    let term_eval = eval_mle_par(&term_coeffs[..term_msg_len], &r_bf[d - term_dim_bits..]);
    if term_eval != proof.final_comb_eval {
        return Err("BaseFold terminal evaluation mismatch".to_string());
    }

    // 3. Query phase: verify Merkle multiproofs and coset folding consistency across every layer.
    let coset0 = 1usize << arities[0];
    let num_cosets0 = cw_len / coset0;
    let log_cosets0 = num_cosets0.ilog2() as usize;
    let mut q0 = tr.columns_with_replacement(b"bf-queries", q_bf, num_cosets0);
    q0.sort_unstable();
    q0.dedup();

    if !merkle::verify::<Poly128, H>(
        &online_root,
        &q0,
        &proof.online_open,
        5 * coset0,
        log_cosets0,
        0,
        online_domain,
    ) {
        return Err("BaseFold online Merkle verify failed".to_string());
    }
    if !merkle::verify::<Poly128, H>(
        &perm_root,
        &q0,
        &proof.perm_open,
        4 * coset0,
        log_cosets0,
        0,
        perm_domain,
    ) {
        return Err("BaseFold perm Merkle verify failed".to_string());
    }
    if !merkle::verify::<Poly128, H>(
        &offline_root,
        &q0,
        &proof.offline_open,
        2 * coset0,
        log_cosets0,
        0,
        offline_domain,
    ) {
        return Err("BaseFold offline Merkle verify failed".to_string());
    }

    let mut folded_vals: Vec<(usize, Poly128)> = Vec::with_capacity(q0.len());
    let mut coset_buf = Poly128::zero_vec(coset0);
    for (slot, &cidx) in q0.iter().enumerate() {
        let on_slice = &proof.online_open.values[slot * 5 * coset0..(slot + 1) * 5 * coset0];
        let perm_slice = &proof.perm_open.values[slot * 4 * coset0..(slot + 1) * 4 * coset0];
        let off_slice = &proof.offline_open.values[slot * 2 * coset0..(slot + 1) * 2 * coset0];
        for p in 0..coset0 {
            let mut acc = Poly128::ZERO;
            for l in 0..5 {
                acc += etas[l] * on_slice[p * 5 + l];
            }
            for l in 0..4 {
                acc += etas[5 + l] * perm_slice[p * 4 + l];
            }
            for l in 0..2 {
                acc += etas[9 + l] * off_slice[p * 2 + l];
            }
            coset_buf[p] = acc;
        }
        let v = fri_fold_coset(&coset_buf, cidx, ntt, d, &r_bf[0..arities[0]]);
        folded_vals.push((cidx, v));
    }

    let mut layer_offset = arities[0];
    let mut cur_cw_len = cw_len >> arities[0];
    for (stage_idx, op) in proof.fri_layer_opens.iter().enumerate() {
        let arity = arities[stage_idx + 1];
        let leaf_w = 1usize << arity;
        let num_leaves = cur_cw_len / leaf_w;
        let mut next_q: Vec<usize> = folded_vals.iter().map(|&(idx, _)| idx >> arity).collect();
        next_q.sort_unstable();
        next_q.dedup();
        let dom = TreeDomain::inner_dynamic(2 + stage_idx, Poly128::NUM_BYTES, leaf_w);
        if !merkle::verify::<Poly128, H>(
            &proof.fri_roots[stage_idx],
            &next_q,
            op,
            leaf_w,
            num_leaves.ilog2() as usize,
            0,
            dom,
        ) {
            return Err(format!(
                "BaseFold FRI stage {stage_idx} Merkle verify failed"
            ));
        }

        for &(pos, expected) in &folded_vals {
            let parent = pos >> arity;
            let offset = pos & (leaf_w - 1);
            let slot = next_q.binary_search(&parent).unwrap();
            let got = op.values[slot * leaf_w + offset];
            if got != expected {
                return Err(format!(
                    "BaseFold FRI consistency failed at stage {stage_idx}, pos {pos}"
                ));
            }
        }
        let mut next_folded = Vec::with_capacity(next_q.len());
        for (slot, &cidx) in next_q.iter().enumerate() {
            let slice = &op.values[slot * leaf_w..(slot + 1) * leaf_w];
            let v = fri_fold_coset(
                slice,
                cidx,
                ntt,
                d - layer_offset,
                &r_bf[layer_offset..layer_offset + arity],
            );
            next_folded.push((cidx, v));
        }
        folded_vals = next_folded;
        layer_offset += arity;
        cur_cw_len >>= arity;
    }

    for &(pos, expected) in &folded_vals {
        if proof.terminal_codeword[pos] != expected {
            return Err(format!("BaseFold terminal consistency failed at pos {pos}"));
        }
    }
    Ok(())
}

// ============================================================================
// Blaze PCS Top-Level Implementation
// ============================================================================

enum BlazeOuterTree {
    Blake3(MerkleTree<Blake3Hash>),
    Sha256(MerkleTree<Sha256Hash>),
}

impl BlazeOuterTree {
    fn root(&self) -> Digest {
        match self {
            Self::Blake3(t) => t.root(),
            Self::Sha256(t) => t.root(),
        }
    }
}

enum BlazeOfflineOracle {
    Blake3(BaseFoldOracle<Blake3Hash>),
    Sha256(BaseFoldOracle<Sha256Hash>),
}

impl BlazeOfflineOracle {
    fn root(&self) -> Digest {
        match self {
            Self::Blake3(o) => o.root(),
            Self::Sha256(o) => o.root(),
        }
    }
}

struct BlazeCommitted {
    codeword: Vec<Poly128>,
    tree: BlazeOuterTree,
}

#[derive(Clone, Debug)]
struct BlazeProof {
    row_evals: Vec<Poly128>,
    u1_rep_val: Poly128,
    online_root: Digest,
    outer_columns: MultiOpening<Poly128>,
    /// Outer query selector sumcheck on `u5`: claims `u5(r5)`.
    outer_sc_msgs: Vec<QuadMsg>,
    u5_at_r5: Poly128,
    /// Accumulation sumcheck `u5 = Acc(u4)` at `r5`: claims `u4(r4)`.
    acc2_sc_msgs: Vec<QuadMsg>,
    u4_at_r4: Poly128,
    /// Accumulation sumcheck `u3 = Acc(u2)` at `z3`: claims `u3(z3)` and `u2(r2)`.
    u3_at_z3: Poly128,
    acc1_sc_msgs: Vec<QuadMsg>,
    u2_at_r2: Poly128,
    /// HyperPlonk grand-product permutation proof for `pi1(u1) = u2` and `pi2(u3) = u4`.
    perm: HyperPlonkPermProof,
    /// Sound 2-step batched BaseFold opening authenticating all inner claims.
    basefold: BaseFoldProof,
}

impl BlazeProof {
    fn pi_bytes(&self) -> usize {
        self.row_evals.len() * Poly128::NUM_BYTES
            + 32 // online_root
            + self.outer_columns.values_bytes()
            + self.outer_columns.authentication_bytes()
            + (self.outer_sc_msgs.len() + self.acc2_sc_msgs.len() + self.acc1_sc_msgs.len())
                * 2
                * Poly128::NUM_BYTES
            + 5 * Poly128::NUM_BYTES // u1_rep_val, u5_at_r5, u4_at_r4, u3_at_z3, u2_at_r2
            + self.perm.size_bytes()
            + self.basefold.size_bytes()
    }
}

/// Build the full list of BaseFold evaluation claims across all 11 polynomials.
#[allow(clippy::too_many_arguments)]
fn build_blaze_basefold_claims(
    log_4k: usize,
    r_col: &[Poly128],
    y_fold: Poly128,
    r_rep: &[Poly128],
    s0: Poly128,
    s1: Poly128,
    u1_rep_val: Poly128,
    r2: Vec<Poly128>,
    u2_at_r2: Poly128,
    z3: Vec<Poly128>,
    u3_at_z3: Poly128,
    r4: Vec<Poly128>,
    u4_at_r4: Poly128,
    r5: Vec<Poly128>,
    u5_at_r5: Poly128,
    r_zc: &[Poly128],
    perm: &HyperPlonkPermProof,
) -> Vec<BaseFoldClaim> {
    let mut pt_u1_eval = r_col.to_vec();
    pt_u1_eval.push(Poly128::ZERO);
    pt_u1_eval.push(Poly128::ZERO);

    let mut pt_rep_zero = r_rep.to_vec();
    pt_rep_zero.push(Poly128::ZERO);
    pt_rep_zero.push(Poly128::ZERO);

    let mut pt_rep_rand = r_rep.to_vec();
    pt_rep_rand.push(s0);
    pt_rep_rand.push(s1);

    let mut pt_root = vec![Poly128::ONE; log_4k];
    pt_root[0] = Poly128::ZERO; // index 2^d - 2 = (0, 1, ..., 1)

    let mut pt_lo = r_zc.to_vec();
    pt_lo.push(Poly128::ZERO);
    let mut pt_hi = r_zc.to_vec();
    pt_hi.push(Poly128::ONE);

    let mut pt_ev = Vec::with_capacity(log_4k);
    pt_ev.push(Poly128::ZERO);
    pt_ev.extend_from_slice(r_zc);
    let mut pt_od = Vec::with_capacity(log_4k);
    pt_od.push(Poly128::ONE);
    pt_od.extend_from_slice(r_zc);

    let mut claims = Vec::with_capacity(39);
    // RAA evaluation, repetition, accumulation, and outer selector claims
    claims.push(BaseFoldClaim {
        poly_idx: 0,
        point: pt_u1_eval,
        value: y_fold,
    });
    claims.push(BaseFoldClaim {
        poly_idx: 0,
        point: pt_rep_zero,
        value: u1_rep_val,
    });
    claims.push(BaseFoldClaim {
        poly_idx: 0,
        point: pt_rep_rand,
        value: u1_rep_val,
    });
    claims.push(BaseFoldClaim {
        poly_idx: 1,
        point: r2,
        value: u2_at_r2,
    });
    claims.push(BaseFoldClaim {
        poly_idx: 2,
        point: z3,
        value: u3_at_z3,
    });
    claims.push(BaseFoldClaim {
        poly_idx: 3,
        point: r4,
        value: u4_at_r4,
    });
    claims.push(BaseFoldClaim {
        poly_idx: 4,
        point: r5,
        value: u5_at_r5,
    });

    // Grand-product root claims: v0(pt_root)=v1(pt_root)=P1, v2(pt_root)=v3(pt_root)=P2
    let gp_targets = [
        perm.grand_products[0],
        perm.grand_products[0],
        perm.grand_products[1],
        perm.grand_products[1],
    ];
    for (k, &val) in gp_targets.iter().enumerate() {
        claims.push(BaseFoldClaim {
            poly_idx: 5 + k,
            point: pt_root.clone(),
            value: val,
        });
    }

    // HyperPlonk zerocheck claims on v_0..v_3 at (r_zc, 0), (r_zc, 1), (0, r_zc), (1, r_zc)
    for k in 0..4 {
        claims.push(BaseFoldClaim {
            poly_idx: 5 + k,
            point: pt_lo.clone(),
            value: perm.v_lo_evals[k],
        });
        claims.push(BaseFoldClaim {
            poly_idx: 5 + k,
            point: pt_hi.clone(),
            value: perm.v_hi_evals[k],
        });
        claims.push(BaseFoldClaim {
            poly_idx: 5 + k,
            point: pt_ev.clone(),
            value: perm.v_even_evals[k],
        });
        claims.push(BaseFoldClaim {
            poly_idx: 5 + k,
            point: pt_od.clone(),
            value: perm.v_odd_evals[k],
        });
    }

    // HyperPlonk zerocheck claims on (u1, u2, u3, u4, pi1, pi2) at (0, r_zc) and (1, r_zc)
    let raw_poly_indices = [0usize, 1, 2, 3, 9, 10];
    for (slot, &pidx) in raw_poly_indices.iter().enumerate() {
        claims.push(BaseFoldClaim {
            poly_idx: pidx,
            point: pt_ev.clone(),
            value: perm.raw_even_evals[slot],
        });
        claims.push(BaseFoldClaim {
            poly_idx: pidx,
            point: pt_od.clone(),
            value: perm.raw_odd_evals[slot],
        });
    }

    claims
}

pub struct BlazePcs {
    log_n: usize,
    log_rows: usize,
    log_cols: usize,
    q_outer: usize,
    q_bf: usize,
    cfg: PcsBackendConfig,
    pi1: Vec<u32>,
    pi2: Vec<u32>,
    pi1_field: Vec<Poly128>,
    pi2_field: Vec<Poly128>,
    offline_oracle: BlazeOfflineOracle,
    inner_ntt: AdditiveNttF128,
    outer_domain: TreeDomain,
    online_domain: TreeDomain,
    perm_domain: TreeDomain,
    offline_domain: TreeDomain,
    audit: PcsSecurityAudit,
}

impl BlazePcs {
    pub fn try_new(log_n: usize, cfg: PcsBackendConfig) -> Result<Self, PcsSecurityAudit> {
        let audit = audit_blaze(log_n, cfg);
        if !audit.available {
            return Err(audit);
        }
        Ok(Self::new_internal(log_n, BLAZE_LOG_ROWS, cfg, audit))
    }

    /// Construct a small-scale Blaze instance for unit testing (bypasses `N >= 2^25` guard).
    pub fn new_unchecked_for_test(log_n: usize, cfg: PcsBackendConfig) -> Self {
        let log_rows = BLAZE_LOG_ROWS.min(log_n.saturating_sub(5));
        let mut audit = audit_blaze(log_n.max(BLAZE_MIN_LOG_N), cfg);
        audit.log_n = log_n;
        Self::new_internal(log_n, log_rows, cfg, audit)
    }

    fn new_internal(
        log_n: usize,
        log_rows: usize,
        cfg: PcsBackendConfig,
        audit: PcsSecurityAudit,
    ) -> Self {
        let log_cols = log_n - log_rows;
        let k = 1usize << log_cols;
        let total_cols = 4 * k; // 2^{log_cols + 2}
        let log_4k = log_cols + 2;

        let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0xB1A2_E999 ^ (log_n as u64));
        let mut pi1: Vec<u32> = (0..total_cols as u32).collect();
        pi1.shuffle(&mut rng);
        let mut pi2: Vec<u32> = (0..total_cols as u32).collect();
        pi2.shuffle(&mut rng);

        let pi1_field: Vec<Poly128> = pi1.iter().map(|&p| Poly128::from_repr(p as u128)).collect();
        let pi2_field: Vec<Poly128> = pi2.iter().map(|&p| Poly128::from_repr(p as u128)).collect();

        let inner_ntt = AdditiveNttF128::standard(log_4k + 1);
        let h = 1usize << log_rows;
        let coset0 = 1usize
            << basefold_arity_schedule(log_4k)
                .first()
                .copied()
                .unwrap_or(0);
        let outer_domain = TreeDomain::outer_main(Poly128::NUM_BYTES, h);
        let online_domain = TreeDomain::inner_dynamic(0, Poly128::NUM_BYTES, 5 * coset0);
        let perm_domain = TreeDomain::inner_dynamic(1, Poly128::NUM_BYTES, 4 * coset0);
        let offline_domain = TreeDomain::inner_static(Poly128::NUM_BYTES, 2 * coset0);

        let offline_oracle = match cfg.hash {
            HashChoice::Blake3 => BlazeOfflineOracle::Blake3(BaseFoldOracle::<Blake3Hash>::commit(
                &[&pi1_field, &pi2_field],
                &inner_ntt,
                offline_domain,
            )),
            HashChoice::Sha256 => BlazeOfflineOracle::Sha256(BaseFoldOracle::<Sha256Hash>::commit(
                &[&pi1_field, &pi2_field],
                &inner_ntt,
                offline_domain,
            )),
        };

        Self {
            log_n,
            log_rows,
            log_cols,
            q_outer: blaze_outer_queries(cfg.target_security_bits),
            q_bf: basefold_queries(cfg.target_security_bits),
            cfg,
            pi1,
            pi2,
            pi1_field,
            pi2_field,
            offline_oracle,
            inner_ntt,
            outer_domain,
            online_domain,
            perm_domain,
            offline_domain,
            audit,
        }
    }

    fn eval_typed<H: HashSpec>(
        &self,
        codeword: &[Poly128],
        outer_tree: &MerkleTree<H>,
        offline_oracle: &BaseFoldOracle<H>,
        evals: &[Poly128],
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, BlazeProof), String> {
        let h = 1usize << self.log_rows;
        let k = 1usize << self.log_cols;
        let total_cols = 4 * k;
        let log_4k = self.log_cols + 2;

        let mut tr = Transcript::<H>::new(b"castor-bench-blaze-v2");
        if !prefix_transcript.is_empty() {
            tr.absorb(b"prefix", prefix_transcript);
        }
        tr.absorb(b"outer-root", &outer_tree.root());
        tr.absorb(b"offline-root", &offline_oracle.root());
        tr.absorb_fields(b"point", point);

        let (r_row, r_col) = point.split_at(self.log_rows);
        let w_row = eq_table_p128(r_row);
        let w_col = eq_table_p128(r_col);

        // 1. Evaluate all `h` rows at `r_col` in parallel over column chunks.
        let row_evals: Vec<Poly128> = evals
            .par_chunks(h * 1024)
            .zip(w_col.par_chunks(1024))
            .fold(
                || Poly128::zero_vec(h),
                |mut acc, (ec, wc)| {
                    for (col, &w) in ec.chunks_exact(h).zip(wc.iter()) {
                        for r in 0..h {
                            acc[r] += w * col[r];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || Poly128::zero_vec(h),
                |mut a, b| {
                    for i in 0..h {
                        a[i] += b[i];
                    }
                    a
                },
            );
        let mut value = Poly128::ZERO;
        for i in 0..h {
            value += w_row[i] * row_evals[i];
        }
        tr.absorb_fields(b"value", &[value]);
        tr.absorb_fields(b"row-evals", &row_evals);

        // Sample `h` independent random row-folding weights per `[BCF+25]` (general linear code
        // proximity gap requires independent random weights rather than powers of a single alpha).
        let row_weights: Vec<Poly128> = (0..h).map(|_| tr.field(b"blaze-row-w")).collect();
        let m_star: Vec<Poly128> = evals
            .par_chunks_exact(h)
            .map(|col| {
                let mut acc = Poly128::ZERO;
                for i in 0..h {
                    acc += row_weights[i] * col[i];
                }
                acc
            })
            .collect();
        let mut y_fold = Poly128::ZERO;
        for i in 0..h {
            y_fold += row_weights[i] * row_evals[i];
        }

        // 2. Build the 5 intermediate RAA vectors (length 4k) and commit via binary BaseFold.
        let mut u1 = Poly128::zero_vec(total_cols);
        for t in 0..4 {
            u1[t * k..(t + 1) * k].copy_from_slice(&m_star);
        }
        let mut u2 = Poly128::zero_vec(total_cols);
        raa_gather_columns(&mut u2, &u1, 1, &self.pi1, None);
        let mut u3 = u2.clone();
        prefix_xor_columns_inplace(&mut u3, 1);
        let mut u4 = Poly128::zero_vec(total_cols);
        raa_gather_columns(&mut u4, &u3, 1, &self.pi2, None);
        let mut u5 = u4.clone();
        prefix_xor_columns_inplace(&mut u5, 1);

        let online_oracle = BaseFoldOracle::<H>::commit(
            &[&u1, &u2, &u3, &u4, &u5],
            &self.inner_ntt,
            self.online_domain,
        );
        let online_root = online_oracle.root();
        tr.absorb(b"online-root", &online_root);

        // 3. Outer consistency queries on the committed RAA codeword; absorb folded column values
        //    into Fiat-Shamir before sampling the batching challenge `lam_q`.
        let mut unique_q = tr.columns_with_replacement(b"blaze-outer-q", self.q_outer, total_cols);
        unique_q.sort_unstable();
        unique_q.dedup();
        let outer_columns = outer_tree.open(codeword, h, &unique_q, 0);
        let mut c_stars = Vec::with_capacity(unique_q.len());
        for slot in 0..unique_q.len() {
            let col = &outer_columns.values[slot * h..(slot + 1) * h];
            let mut c_star = Poly128::ZERO;
            for i in 0..h {
                c_star += row_weights[i] * col[i];
            }
            c_stars.push(c_star);
        }
        tr.absorb_fields(b"blaze-outer-cstar", &c_stars);

        let lam_q = tr.field(b"blaze-lam-q");
        let mut selector = Poly128::zero_vec(total_cols);
        let mut lam_pow = Poly128::ONE;
        for &col_idx in &unique_q {
            selector[col_idx] += lam_pow;
            lam_pow *= lam_q;
        }
        let (outer_sc_msgs, r5, u5_at_r5, _sel_r5) =
            prove_quad_sumcheck(u5.clone(), selector, &mut tr, b"blaze-outer-sc");
        tr.absorb_fields(b"blaze-u5-r5", &[u5_at_r5]);

        // 4a. Accumulation check `u5 = Acc(u4)` at `r5`: `sum_y GEQ(r5, y) * u4(y) = u5(r5)`.
        let geq_r5 = geq_table_p128(&r5);
        let (acc2_sc_msgs, r4, u4_at_r4, _geq2) =
            prove_quad_sumcheck(u4.clone(), geq_r5, &mut tr, b"blaze-acc2-sc");
        tr.absorb_fields(b"blaze-u4-r4", &[u4_at_r4]);

        // 4b. Accumulation check `u3 = Acc(u2)` at random `z3`: `sum_y GEQ(z3, y) * u2(y) = u3(z3)`.
        let z3: Vec<Poly128> = (0..log_4k).map(|_| tr.field(b"blaze-z3")).collect();
        let u3_at_z3 = eval_mle_par(&u3, &z3);
        tr.absorb_fields(b"blaze-u3-z3", &[u3_at_z3]);
        let geq_z3 = geq_table_p128(&z3);
        let (acc1_sc_msgs, r2, u2_at_r2, _geq1) =
            prove_quad_sumcheck(u2.clone(), geq_z3, &mut tr, b"blaze-acc1-sc");
        tr.absorb_fields(b"blaze-u2-r2", &[u2_at_r2]);

        // 4c. HyperPlonk grand-product permutation check proving `u2 = pi1(u1)` and `u4 = pi2(u3)`.
        let gamma1 = tr.field(b"blaze-perm-g1");
        let gamma2 = tr.field(b"blaze-perm-g2");
        let build_perm_leaf = |vals: &[Poly128], perm_opt: Option<&[Poly128]>| -> Vec<Poly128> {
            (0..total_cols)
                .into_par_iter()
                .map(|j| {
                    let idx_f = match perm_opt {
                        Some(p) => p[j],
                        None => Poly128::from_repr(j as u128),
                    };
                    vals[j] + gamma1 * idx_f + gamma2
                })
                .collect()
        };
        let leaf_u1 = build_perm_leaf(&u1, None);
        let leaf_u2 = build_perm_leaf(&u2, Some(&self.pi1_field));
        let leaf_u3 = build_perm_leaf(&u3, None);
        let leaf_u4 = build_perm_leaf(&u4, Some(&self.pi2_field));

        let (v0, p1_a) = build_hyperplonk_product_tree(&leaf_u1);
        let (v1, p1_b) = build_hyperplonk_product_tree(&leaf_u2);
        let (v2, p2_a) = build_hyperplonk_product_tree(&leaf_u3);
        let (v3, p2_b) = build_hyperplonk_product_tree(&leaf_u4);
        debug_assert_eq!(p1_a, p1_b, "pi1 permutation product mismatch");
        debug_assert_eq!(p2_a, p2_b, "pi2 permutation product mismatch");
        let grand_products = [p1_a, p2_a];

        let perm_oracle = BaseFoldOracle::<H>::commit(
            &[&v0, &v1, &v2, &v3],
            &self.inner_ntt,
            self.perm_domain,
        );
        let perm_root = perm_oracle.root();

        let (perm, r_zc) = prove_perm_zerocheck(
            [leaf_u1, leaf_u2, leaf_u3, leaf_u4],
            [&v0, &v1, &v2, &v3],
            [&u1, &u2, &u3, &u4, &self.pi1_field, &self.pi2_field],
            perm_root,
            grand_products,
            &mut tr,
        );

        // 4d. Schwartz-Zippel repetition check `u1(r_rep, s0, s1) == u1(r_rep, 0, 0)`.
        let r_rep: Vec<Poly128> = (0..self.log_cols)
            .map(|_| tr.field(b"blaze-rep-pt"))
            .collect();
        let s0 = tr.field(b"blaze-rep-s0");
        let s1 = tr.field(b"blaze-rep-s1");
        let u1_rep_val = eval_mle_par(&m_star, &r_rep);
        tr.absorb_fields(b"blaze-rep-val", &[u1_rep_val]);

        // 5. Sound 2-step batched binary BaseFold opening of ALL inner claims across 11 polynomials.
        let claims = build_blaze_basefold_claims(
            log_4k,
            r_col,
            y_fold,
            &r_rep,
            s0,
            s1,
            u1_rep_val,
            r2,
            u2_at_r2,
            z3,
            u3_at_z3,
            r4,
            u4_at_r4,
            r5,
            u5_at_r5,
            &r_zc,
            &perm,
        );
        let basefold = basefold_prove(
            [
                &u1,
                &u2,
                &u3,
                &u4,
                &u5,
                &v0,
                &v1,
                &v2,
                &v3,
                &self.pi1_field,
                &self.pi2_field,
            ],
            &online_oracle,
            &perm_oracle,
            offline_oracle,
            &claims,
            &self.inner_ntt,
            self.q_bf,
            &mut tr,
        );

        Ok((
            value,
            BlazeProof {
                row_evals,
                u1_rep_val,
                online_root,
                outer_columns,
                outer_sc_msgs,
                u5_at_r5,
                acc2_sc_msgs,
                u4_at_r4,
                u3_at_z3,
                acc1_sc_msgs,
                u2_at_r2,
                perm,
                basefold,
            },
        ))
    }

    fn verify_typed<H: HashSpec>(
        &self,
        outer_root: Digest,
        offline_root: Digest,
        point: &[Poly128],
        value: Poly128,
        proof: &BlazeProof,
        prefix_transcript: &[u8],
    ) -> Result<(), String> {
        let h = 1usize << self.log_rows;
        let k = 1usize << self.log_cols;
        let total_cols = 4 * k;
        let log_4k = self.log_cols + 2;
        if proof.row_evals.len() != h {
            return Err("Blaze row_evals length mismatch".to_string());
        }

        let mut tr = Transcript::<H>::new(b"castor-bench-blaze-v2");
        if !prefix_transcript.is_empty() {
            tr.absorb(b"prefix", prefix_transcript);
        }
        tr.absorb(b"outer-root", &outer_root);
        tr.absorb(b"offline-root", &offline_root);
        tr.absorb_fields(b"point", point);

        let (r_row, r_col) = point.split_at(self.log_rows);
        let w_row = eq_table_p128(r_row);
        let mut expected_val = Poly128::ZERO;
        for (w, &re) in w_row.iter().zip(proof.row_evals.iter()) {
            expected_val += *w * re;
        }
        if expected_val != value {
            return Err("Blaze row_evals do not match claimed evaluation".to_string());
        }
        tr.absorb_fields(b"value", &[value]);
        tr.absorb_fields(b"row-evals", &proof.row_evals);

        let row_weights: Vec<Poly128> = (0..h).map(|_| tr.field(b"blaze-row-w")).collect();
        let mut y_fold = Poly128::ZERO;
        for (w, &re) in row_weights.iter().zip(proof.row_evals.iter()) {
            y_fold += *w * re;
        }

        tr.absorb(b"online-root", &proof.online_root);

        // 3. Outer Merkle verify, absorb folded opened columns, & outer selector sumcheck.
        let mut unique_q = tr.columns_with_replacement(b"blaze-outer-q", self.q_outer, total_cols);
        unique_q.sort_unstable();
        unique_q.dedup();
        if !merkle::verify::<Poly128, H>(
            &outer_root,
            &unique_q,
            &proof.outer_columns,
            h,
            log_4k,
            0,
            self.outer_domain,
        ) {
            return Err("Blaze outer Merkle verify failed".to_string());
        }

        let mut c_stars = Vec::with_capacity(unique_q.len());
        for slot in 0..unique_q.len() {
            let col = &proof.outer_columns.values[slot * h..(slot + 1) * h];
            let mut c_star = Poly128::ZERO;
            for i in 0..h {
                c_star += row_weights[i] * col[i];
            }
            c_stars.push(c_star);
        }
        tr.absorb_fields(b"blaze-outer-cstar", &c_stars);

        let lam_q = tr.field(b"blaze-lam-q");
        let mut outer_target = Poly128::ZERO;
        let mut lam_pow = Poly128::ONE;
        for &c_star in &c_stars {
            outer_target += lam_pow * c_star;
            lam_pow *= lam_q;
        }
        if proof.outer_sc_msgs.len() != log_4k {
            return Err("Blaze outer sumcheck round count mismatch".to_string());
        }
        let (r5, outer_final) = verify_quad_sumcheck(
            outer_target,
            &proof.outer_sc_msgs,
            &mut tr,
            b"blaze-outer-sc",
        );
        let mut sel_r5 = Poly128::ZERO;
        let mut lam_pow = Poly128::ONE;
        for &col_idx in &unique_q {
            sel_r5 += lam_pow * eq_eval_index_p128(&r5, col_idx);
            lam_pow *= lam_q;
        }
        if proof.u5_at_r5 * sel_r5 != outer_final {
            return Err("Blaze outer selector sumcheck final mismatch".to_string());
        }
        tr.absorb_fields(b"blaze-u5-r5", &[proof.u5_at_r5]);

        // 4a. Verify `u5 = Acc(u4)`.
        if proof.acc2_sc_msgs.len() != log_4k {
            return Err("Blaze acc2 sumcheck round count mismatch".to_string());
        }
        let (r4, acc2_final) = verify_quad_sumcheck(
            proof.u5_at_r5,
            &proof.acc2_sc_msgs,
            &mut tr,
            b"blaze-acc2-sc",
        );
        if proof.u4_at_r4 * geq_eval_p128(&r5, &r4) != acc2_final {
            return Err("Blaze acc2 sumcheck final mismatch".to_string());
        }
        tr.absorb_fields(b"blaze-u4-r4", &[proof.u4_at_r4]);

        // 4b. Verify `u3 = Acc(u2)`.
        let z3: Vec<Poly128> = (0..log_4k).map(|_| tr.field(b"blaze-z3")).collect();
        tr.absorb_fields(b"blaze-u3-z3", &[proof.u3_at_z3]);
        if proof.acc1_sc_msgs.len() != log_4k {
            return Err("Blaze acc1 sumcheck round count mismatch".to_string());
        }
        let (r2, acc1_final) = verify_quad_sumcheck(
            proof.u3_at_z3,
            &proof.acc1_sc_msgs,
            &mut tr,
            b"blaze-acc1-sc",
        );
        if proof.u2_at_r2 * geq_eval_p128(&z3, &r2) != acc1_final {
            return Err("Blaze acc1 sumcheck final mismatch".to_string());
        }
        tr.absorb_fields(b"blaze-u2-r2", &[proof.u2_at_r2]);

        // 4c. Verify HyperPlonk grand-product permutation zerocheck.
        let gamma1 = tr.field(b"blaze-perm-g1");
        let gamma2 = tr.field(b"blaze-perm-g2");
        let r_zc = verify_perm_zerocheck(log_4k, gamma1, gamma2, &proof.perm, &mut tr)?;

        // 4d. Repetition consistency check on `u1`.
        let r_rep: Vec<Poly128> = (0..self.log_cols)
            .map(|_| tr.field(b"blaze-rep-pt"))
            .collect();
        let s0 = tr.field(b"blaze-rep-s0");
        let s1 = tr.field(b"blaze-rep-s1");
        tr.absorb_fields(b"blaze-rep-val", &[proof.u1_rep_val]);

        // 5. Verify sound 2-step batched BaseFold opening.
        let claims = build_blaze_basefold_claims(
            log_4k,
            r_col,
            y_fold,
            &r_rep,
            s0,
            s1,
            proof.u1_rep_val,
            r2,
            proof.u2_at_r2,
            z3,
            proof.u3_at_z3,
            r4,
            proof.u4_at_r4,
            r5,
            proof.u5_at_r5,
            &r_zc,
            &proof.perm,
        );
        basefold_verify(
            log_4k,
            proof.online_root,
            proof.perm.perm_root,
            offline_root,
            self.online_domain,
            self.perm_domain,
            self.offline_domain,
            &claims,
            &proof.basefold,
            &self.inner_ntt,
            self.q_bf,
            &mut tr,
        )
    }
}

impl DensePcs for BlazePcs {
    fn scheme(&self) -> PcsScheme {
        PcsScheme::Blaze
    }

    fn log_n(&self) -> usize {
        self.log_n
    }

    fn audit(&self) -> PcsSecurityAudit {
        self.audit.clone()
    }

    fn commit(
        &self,
        evals: &[Poly128],
        _prepared: &PreparedWitness,
    ) -> Result<(CommittedHandle, f64, Option<(f64, f64)>), String> {
        let h = 1usize << self.log_rows;
        let k = 1usize << self.log_cols;
        let total_cols = 4 * k;
        assert_eq!(evals.len(), h * k);

        let t0 = Instant::now();
        let col_mask = k - 1;
        let mut buf1 = Poly128::zero_vec(total_cols * h);
        let mut codeword = Poly128::zero_vec(total_cols * h);
        raa_gather_columns(&mut buf1, evals, h, &self.pi1, Some(col_mask));
        prefix_xor_columns_inplace(&mut buf1, h);
        raa_gather_columns(&mut codeword, &buf1, h, &self.pi2, None);
        drop(buf1);
        prefix_xor_columns_inplace(&mut codeword, h);

        let (tree, cm_digest) = match self.cfg.hash {
            HashChoice::Blake3 => {
                let t = MerkleTree::<Blake3Hash>::new(&codeword, h, self.outer_domain);
                let root = t.root();
                (BlazeOuterTree::Blake3(t), root)
            }
            HashChoice::Sha256 => {
                let t = MerkleTree::<Sha256Hash>::new(&codeword, h, self.outer_domain);
                let root = t.root();
                (BlazeOuterTree::Sha256(t), root)
            }
        };
        let commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((
            CommittedHandle {
                inner: Box::new(BlazeCommitted { codeword, tree }),
                cm_bytes: 32,
                cm_digest,
                cm_ell0: [0u8; 32],
            },
            commit_ms,
            None,
        ))
    }

    fn eval(
        &self,
        committed: &CommittedHandle,
        evals: &[Poly128],
        _prepared: &PreparedWitness,
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, PcsProofBlob, f64, Option<CastorInternalBreakdown>), String> {
        let c = committed
            .inner
            .downcast_ref::<BlazeCommitted>()
            .ok_or("Blaze committed handle mismatch")?;
        let t0 = Instant::now();
        let (value, proof) = match (&c.tree, &self.offline_oracle) {
            (BlazeOuterTree::Blake3(t), BlazeOfflineOracle::Blake3(off)) => {
                self.eval_typed(&c.codeword, t, off, evals, point, prefix_transcript)?
            }
            (BlazeOuterTree::Sha256(t), BlazeOfflineOracle::Sha256(off)) => {
                self.eval_typed(&c.codeword, t, off, evals, point, prefix_transcript)?
            }
            _ => return Err("Blaze hash mismatch".to_string()),
        };
        let eval_ms = t0.elapsed().as_secs_f64() * 1e3;
        let pi_bytes = proof.pi_bytes();
        Ok((
            value,
            PcsProofBlob {
                inner: Box::new(proof),
                pi_bytes,
            },
            eval_ms,
            None,
        ))
    }

    fn verify(
        &self,
        committed: &CommittedHandle,
        point: &[Poly128],
        value: Poly128,
        proof: &PcsProofBlob,
        prefix_transcript: &[u8],
    ) -> Result<f64, String> {
        let c = committed
            .inner
            .downcast_ref::<BlazeCommitted>()
            .ok_or("Blaze committed handle mismatch")?;
        let p = proof
            .inner
            .downcast_ref::<BlazeProof>()
            .ok_or("Blaze proof mismatch")?;
        let t0 = Instant::now();
        match self.cfg.hash {
            HashChoice::Blake3 => self.verify_typed::<Blake3Hash>(
                c.tree.root(),
                self.offline_oracle.root(),
                point,
                value,
                p,
                prefix_transcript,
            )?,
            HashChoice::Sha256 => self.verify_typed::<Sha256Hash>(
                c.tree.root(),
                self.offline_oracle.root(),
                point,
                value,
                p,
                prefix_transcript,
            )?,
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{evaluate_multilinear_lsb, random_point, random_poly128_vec};

    #[test]
    fn hyperplonk_product_tree_satisfies_all_node_identities() {
        for d in [2usize, 3, 6, 10] {
            let n = 1usize << d;
            let half = n >> 1;
            let leaves = random_poly128_vec(n, 0x5151_0000 ^ d as u64);
            let (v, gp) = build_hyperplonk_product_tree(&leaves);
            let mut expected = Poly128::ONE;
            for &x in &leaves {
                expected *= x;
            }
            assert_eq!(gp, expected);
            assert_eq!(v[n - 2], expected);
            assert_eq!(v[n - 1], Poly128::ZERO);
            for i in 0..half {
                assert_eq!(v[i], leaves[2 * i] * leaves[2 * i + 1]);
                assert_eq!(v[half + i], v[2 * i] * v[2 * i + 1]);
            }
        }
    }

    #[test]
    fn blaze_honest_and_adversarial_soundness_checks() {
        let log_n = 12usize;
        let evals = random_poly128_vec(1 << log_n, 0xB1A2_1234);
        let point = random_point(log_n, 0xB1A2_5678);
        let expected_val = evaluate_multilinear_lsb(&evals, &point);

        for hash in [HashChoice::Blake3, HashChoice::Sha256] {
            let cfg = PcsBackendConfig {
                hash,
                ..PcsBackendConfig::default()
            };
            let pcs = BlazePcs::new_unchecked_for_test(log_n, cfg);
            let prep = pcs.prepare_witness(&evals);
            let (cm, _, _) = pcs.commit(&evals, &prep).unwrap();
            let (val, proof_blob, _, _) = pcs.eval(&cm, &evals, &prep, &point, b"ctx").unwrap();
            assert_eq!(val, expected_val);
            pcs.verify(&cm, &point, val, &proof_blob, b"ctx").unwrap();

            // Tamper with BaseFold Step 5a `evals_at_rsc`, Step 5b `final_comb_eval`,
            // HyperPlonk grand product, and zerocheck message: every forgery must reject.
            let orig = proof_blob.inner.downcast_ref::<BlazeProof>().unwrap();

            let mut p_rsc = orig.clone();
            p_rsc.basefold.evals_at_rsc[0] += Poly128::ONE;
            let b_rsc = PcsProofBlob {
                inner: Box::new(p_rsc),
                pi_bytes: proof_blob.pi_bytes,
            };
            assert!(pcs.verify(&cm, &point, val, &b_rsc, b"ctx").is_err());

            let mut p_fin = orig.clone();
            p_fin.basefold.final_comb_eval += Poly128::ONE;
            let b_fin = PcsProofBlob {
                inner: Box::new(p_fin),
                pi_bytes: proof_blob.pi_bytes,
            };
            assert!(pcs.verify(&cm, &point, val, &b_fin, b"ctx").is_err());

            let mut p_gp = orig.clone();
            p_gp.perm.grand_products[0] = Poly128::ZERO;
            let b_gp = PcsProofBlob {
                inner: Box::new(p_gp),
                pi_bytes: proof_blob.pi_bytes,
            };
            assert!(pcs.verify(&cm, &point, val, &b_gp, b"ctx").is_err());

            let mut p_zc = orig.clone();
            p_zc.perm.zc_msgs[0].c0 += Poly128::ONE;
            let b_zc = PcsProofBlob {
                inner: Box::new(p_zc),
                pi_bytes: proof_blob.pi_bytes,
            };
            assert!(pcs.verify(&cm, &point, val, &b_zc, b"ctx").is_err());
        }
    }

    #[test]
    fn blaze_rejects_forged_zero_matrix_evaluation_attack() {
        // Simulates a full forging prover reproducing the exact zero-matrix attack that broke the
        // old 1-step BaseFold (7 unknowns / 2 eqs):
        //   1. Commit to an all-zero matrix (`outer_root` commits C = 0).
        //   2. Claim a nonzero evaluation `fake_val` with `row_evals[0] = fake_val / w_row[0]`
        //      (passes Step 1 row_evals check!).
        //   3. Keep honest zero inner codewords `u1..u5 = 0`, valid HyperPlonk permutation trees,
        //      and honest Steps 2–4 proofs (passes Steps 2, 3, 4a, 4b, 4c, 4d!).
        //   4. Solve for a fake `evals_at_rsc[0]` AFTER `r_sc` so BaseFold Step 5a passes 100%.
        //   5. In Step 5b, keep honest FRI / Merkle openings and try BOTH possible `final_comb_eval`
        //      assignments (matching sumcheck vs matching `terminal_codeword`): verifier must
        //      reject BOTH inside Step 5b!
        let log_n = 12usize;
        let zero_evals = Poly128::zero_vec(1 << log_n);
        let point = random_point(log_n, 0xDEAD_BEEF);
        let cfg = PcsBackendConfig::default();
        let pcs = BlazePcs::new_unchecked_for_test(log_n, cfg);
        let prep = pcs.prepare_witness(&zero_evals);
        let (cm, _, _) = pcs.commit(&zero_evals, &prep).unwrap();

        let committed = cm.inner.downcast_ref::<BlazeCommitted>().unwrap();
        let BlazeOuterTree::Blake3(outer_tree) = &committed.tree else {
            panic!("expected Blake3 outer tree");
        };
        let BlazeOfflineOracle::Blake3(offline_oracle) = &pcs.offline_oracle else {
            panic!("expected Blake3 offline oracle");
        };

        let h = 1usize << pcs.log_rows;
        let k = 1usize << pcs.log_cols;
        let total_cols = 4 * k;
        let log_4k = pcs.log_cols + 2;
        let (r_row, r_col) = point.split_at(pcs.log_rows);
        let w_row = eq_table_p128(r_row);
        assert_ne!(w_row[0], Poly128::ZERO);

        let fake_val = Poly128::from_repr(0x1337);
        let mut row_evals = Poly128::zero_vec(h);
        row_evals[0] = fake_val * w_row[0].try_inverse().unwrap();

        // Replay exact Fiat-Shamir transcript through Steps 1..4 with honest zero inner vectors.
        let mut tr = Transcript::<Blake3Hash>::new(b"castor-bench-blaze-v2");
        tr.absorb(b"prefix", b"ctx");
        tr.absorb(b"outer-root", &outer_tree.root());
        tr.absorb(b"offline-root", &offline_oracle.root());
        tr.absorb_fields(b"point", &point);
        tr.absorb_fields(b"value", &[fake_val]);
        tr.absorb_fields(b"row-evals", &row_evals);

        let row_weights: Vec<Poly128> = (0..h).map(|_| tr.field(b"blaze-row-w")).collect();
        let y_fold = row_weights[0] * row_evals[0];
        assert_ne!(y_fold, Poly128::ZERO);

        let z = Poly128::zero_vec(total_cols);
        let online_oracle = BaseFoldOracle::<Blake3Hash>::commit(
            &[&z, &z, &z, &z, &z],
            &pcs.inner_ntt,
            pcs.online_domain,
        );
        let online_root = online_oracle.root();
        tr.absorb(b"online-root", &online_root);

        let mut unique_q = tr.columns_with_replacement(b"blaze-outer-q", pcs.q_outer, total_cols);
        unique_q.sort_unstable();
        unique_q.dedup();
        let outer_columns = outer_tree.open(&committed.codeword, h, &unique_q, 0);
        let c_stars = Poly128::zero_vec(unique_q.len());
        tr.absorb_fields(b"blaze-outer-cstar", &c_stars);

        let lam_q = tr.field(b"blaze-lam-q");
        let mut selector = Poly128::zero_vec(total_cols);
        let mut lam_pow = Poly128::ONE;
        for &col_idx in &unique_q {
            selector[col_idx] += lam_pow;
            lam_pow *= lam_q;
        }
        let (outer_sc_msgs, r5, u5_at_r5, _) =
            prove_quad_sumcheck(z.clone(), selector, &mut tr, b"blaze-outer-sc");
        tr.absorb_fields(b"blaze-u5-r5", &[u5_at_r5]);

        let geq_r5 = geq_table_p128(&r5);
        let (acc2_sc_msgs, r4, u4_at_r4, _) =
            prove_quad_sumcheck(z.clone(), geq_r5, &mut tr, b"blaze-acc2-sc");
        tr.absorb_fields(b"blaze-u4-r4", &[u4_at_r4]);

        let z3: Vec<Poly128> = (0..log_4k).map(|_| tr.field(b"blaze-z3")).collect();
        let u3_at_z3 = Poly128::ZERO;
        tr.absorb_fields(b"blaze-u3-z3", &[u3_at_z3]);
        let geq_z3 = geq_table_p128(&z3);
        let (acc1_sc_msgs, r2, u2_at_r2, _) =
            prove_quad_sumcheck(z.clone(), geq_z3, &mut tr, b"blaze-acc1-sc");
        tr.absorb_fields(b"blaze-u2-r2", &[u2_at_r2]);

        let gamma1 = tr.field(b"blaze-perm-g1");
        let gamma2 = tr.field(b"blaze-perm-g2");
        let leaf_id: Vec<Poly128> = (0..total_cols)
            .map(|j| gamma1 * Poly128::from_repr(j as u128) + gamma2)
            .collect();
        let leaf_p1: Vec<Poly128> = (0..total_cols)
            .map(|j| gamma1 * pcs.pi1_field[j] + gamma2)
            .collect();
        let leaf_p2: Vec<Poly128> = (0..total_cols)
            .map(|j| gamma1 * pcs.pi2_field[j] + gamma2)
            .collect();
        let (v0, p1) = build_hyperplonk_product_tree(&leaf_id);
        let (v1, _) = build_hyperplonk_product_tree(&leaf_p1);
        let (v2, p2) = build_hyperplonk_product_tree(&leaf_id);
        let (v3, _) = build_hyperplonk_product_tree(&leaf_p2);
        let perm_oracle = BaseFoldOracle::<Blake3Hash>::commit(
            &[&v0, &v1, &v2, &v3],
            &pcs.inner_ntt,
            pcs.perm_domain,
        );
        let (perm, r_zc) = prove_perm_zerocheck(
            [leaf_id.clone(), leaf_p1, leaf_id, leaf_p2],
            [&v0, &v1, &v2, &v3],
            [&z, &z, &z, &z, &pcs.pi1_field, &pcs.pi2_field],
            perm_oracle.root(),
            [p1, p2],
            &mut tr,
        );

        let r_rep: Vec<Poly128> = (0..pcs.log_cols)
            .map(|_| tr.field(b"blaze-rep-pt"))
            .collect();
        let s0 = tr.field(b"blaze-rep-s0");
        let s1 = tr.field(b"blaze-rep-s1");
        let u1_rep_val = Poly128::ZERO;
        tr.absorb_fields(b"blaze-rep-val", &[u1_rep_val]);

        let claims = build_blaze_basefold_claims(
            log_4k,
            r_col,
            y_fold,
            &r_rep,
            s0,
            s1,
            u1_rep_val,
            r2,
            u2_at_r2,
            z3,
            u3_at_z3,
            r4,
            u4_at_r4,
            r5,
            u5_at_r5,
            &r_zc,
            &perm,
        );
        let all_polys: [&[Poly128]; NUM_BF_POLYS] = [
            &z,
            &z,
            &z,
            &z,
            &z,
            &v0,
            &v1,
            &v2,
            &v3,
            &pcs.pi1_field,
            &pcs.pi2_field,
        ];

        // Step 5a: run honest sumcheck messages, then solve for fake `evals_at_rsc[0]` so
        // `expected_batch == batch_claim` holds identically despite the forged `y_fold`.
        let gammas: Vec<Poly128> = (0..claims.len()).map(|_| tr.field(b"bf-gamma")).collect();
        let mut weights: Vec<Vec<Poly128>> = (0..NUM_BF_POLYS)
            .map(|_| Poly128::zero_vec(total_cols))
            .collect();
        for (cl, &g) in claims.iter().zip(&gammas) {
            let eq = eq_table_p128(&cl.point);
            for (dst, &src) in weights[cl.poly_idx].iter_mut().zip(&eq) {
                *dst += g * src;
            }
        }
        let mut polys_cur: Vec<Vec<Poly128>> = all_polys.iter().map(|p| p.to_vec()).collect();
        let mut batch_sc_msgs = Vec::with_capacity(log_4k);
        let mut r_sc = Vec::with_capacity(log_4k);
        for _ in 0..log_4k {
            let half = polys_cur[0].len() >> 1;
            let (mut s0_g, mut s2_g) = (Poly128::ZERO, Poly128::ZERO);
            for i in 0..half {
                for b in 0..NUM_BF_POLYS {
                    let (w0, w1) = (weights[b][2 * i], weights[b][2 * i + 1]);
                    let (f0, f1) = (polys_cur[b][2 * i], polys_cur[b][2 * i + 1]);
                    s0_g += w0 * f0;
                    s2_g += (w0 + w1) * (f0 + f1);
                }
            }
            tr.absorb_fields(b"bf-batch-sc", &[s0_g, s2_g]);
            let r = tr.field(b"bf-batch-r");
            batch_sc_msgs.push(QuadMsg { g0: s0_g, g2: s2_g });
            r_sc.push(r);
            for b in 0..NUM_BF_POLYS {
                weights[b] = fold_half_p128(&weights[b], r);
                polys_cur[b] = fold_half_p128(&polys_cur[b], r);
            }
        }
        let mut forged_evals_at_rsc: [Poly128; NUM_BF_POLYS] =
            core::array::from_fn(|b| polys_cur[b][0]);
        let r_sc_prod = r_sc.iter().copied().fold(Poly128::ONE, |a, b| a * b);
        let coeff_0: Poly128 = claims
            .iter()
            .zip(&gammas)
            .filter(|(cl, _)| cl.poly_idx == 0)
            .map(|(cl, &g)| g * eq_eval_p128(&cl.point, &r_sc))
            .fold(Poly128::ZERO, |a, b| a + b);
        let fake_e0_shift = (r_sc_prod * gammas[0] * y_fold) * coeff_0.try_inverse().unwrap();
        assert_ne!(fake_e0_shift, Poly128::ZERO);
        forged_evals_at_rsc[0] += fake_e0_shift;
        tr.absorb_fields(b"bf-evals-rsc", &forged_evals_at_rsc);

        // Step 5b: run honest FRI on the true committed polynomials so every Merkle/FRI check
        // passes, then test BOTH choices for the single scalar `final_comb_eval`.
        let etas: [Poly128; NUM_BF_POLYS] = core::array::from_fn(|_| tr.field(b"bf-eta"));
        let mut f_comb = Poly128::zero_vec(total_cols);
        for idx in 0..total_cols {
            let mut acc = Poly128::ZERO;
            for b in 0..NUM_BF_POLYS {
                acc += etas[b] * all_polys[b][idx];
            }
            f_comb[idx] = acc;
        }
        let mut w_comb = eq_table_p128(&r_sc);
        let cw_len = total_cols * 2;
        let mut cw = Poly128::zero_vec(cw_len);
        for pos in 0..cw_len {
            let mut acc = Poly128::ZERO;
            for l in 0..5 {
                acc += etas[l] * online_oracle.codeword[pos * 5 + l];
            }
            for l in 0..4 {
                acc += etas[5 + l] * perm_oracle.codeword[pos * 4 + l];
            }
            for l in 0..2 {
                acc += etas[9 + l] * offline_oracle.codeword[pos * 2 + l];
            }
            cw[pos] = acc;
        }
        let arities = basefold_arity_schedule(log_4k);
        let mut bf_sc_msgs = Vec::with_capacity(log_4k);
        let mut r_bf = Vec::with_capacity(log_4k);
        let mut fri_trees = Vec::new();
        let mut fri_roots = Vec::new();
        let mut round = 0usize;
        for (stage_idx, &arity) in arities.iter().enumerate() {
            for _ in 0..arity {
                let half = f_comb.len() >> 1;
                let (mut s0_g, mut s2_g) = (Poly128::ZERO, Poly128::ZERO);
                for i in 0..half {
                    let (w0, w1) = (w_comb[2 * i], w_comb[2 * i + 1]);
                    let (f0, f1) = (f_comb[2 * i], f_comb[2 * i + 1]);
                    s0_g += w0 * f0;
                    s2_g += (w0 + w1) * (f0 + f1);
                }
                tr.absorb_fields(b"bf-sc", &[s0_g, s2_g]);
                let r = tr.field(b"bf-r");
                bf_sc_msgs.push(QuadMsg { g0: s0_g, g2: s2_g });
                r_bf.push(r);
                w_comb = fold_half_p128(&w_comb, r);
                f_comb = fold_half_p128(&f_comb, r);
                cw = fri_fold_one_round(&cw, &pcs.inner_ntt, log_4k - round, r);
                round += 1;
            }
            if stage_idx + 1 < arities.len() {
                let leaf_w = 1usize << arities[stage_idx + 1];
                let dom = TreeDomain::inner_dynamic(2 + stage_idx, Poly128::NUM_BYTES, leaf_w);
                let tree = MerkleTree::<Blake3Hash>::new(&cw, leaf_w, dom);
                let root = tree.root();
                tr.absorb(b"bf-fri-root", &root);
                fri_roots.push(root);
                fri_trees.push((cw.clone(), tree, leaf_w));
            }
        }
        let terminal_codeword = cw;
        tr.absorb_fields(b"bf-term", &terminal_codeword);
        while round < log_4k {
            let half = f_comb.len() >> 1;
            let (mut s0_g, mut s2_g) = (Poly128::ZERO, Poly128::ZERO);
            for i in 0..half {
                let (w0, w1) = (w_comb[2 * i], w_comb[2 * i + 1]);
                let (f0, f1) = (f_comb[2 * i], f_comb[2 * i + 1]);
                s0_g += w0 * f0;
                s2_g += (w0 + w1) * (f0 + f1);
            }
            tr.absorb_fields(b"bf-sc", &[s0_g, s2_g]);
            let r = tr.field(b"bf-r");
            bf_sc_msgs.push(QuadMsg { g0: s0_g, g2: s2_g });
            r_bf.push(r);
            w_comb = fold_half_p128(&w_comb, r);
            f_comb = fold_half_p128(&f_comb, r);
            round += 1;
        }
        let true_final_comb_eval = f_comb[0];
        let mut forged_bf_claim = Poly128::ZERO;
        for (eta, &e) in etas.iter().zip(&forged_evals_at_rsc) {
            forged_bf_claim += *eta * e;
        }
        for (&msg, &r) in bf_sc_msgs.iter().zip(&r_bf) {
            forged_bf_claim = msg.eval(forged_bf_claim, r);
        }
        let sumcheck_matching_final =
            forged_bf_claim * eq_eval_p128(&r_sc, &r_bf).try_inverse().unwrap();
        assert_ne!(sumcheck_matching_final, true_final_comb_eval);

        let build_forged_proof = |final_comb_eval: Poly128| -> PcsProofBlob {
            let mut tr_q = tr.clone();
            tr_q.absorb_fields(b"bf-final-eval", &[final_comb_eval]);
            let coset0 = 1usize << arities[0];
            let num_cosets0 = cw_len / coset0;
            let mut q0 = tr_q.columns_with_replacement(b"bf-queries", pcs.q_bf, num_cosets0);
            q0.sort_unstable();
            q0.dedup();
            let online_open = online_oracle
                .tree
                .open(&online_oracle.codeword, 5 * coset0, &q0, 0);
            let perm_open = perm_oracle
                .tree
                .open(&perm_oracle.codeword, 4 * coset0, &q0, 0);
            let offline_open = offline_oracle
                .tree
                .open(&offline_oracle.codeword, 2 * coset0, &q0, 0);
            let mut fri_layer_opens = Vec::with_capacity(fri_trees.len());
            let mut cur_q = q0;
            for (stage_idx, (layer_cw, tree, leaf_w)) in fri_trees.iter().enumerate() {
                let shift = arities[stage_idx + 1];
                let mut next_q: Vec<usize> = cur_q.iter().map(|&idx| idx >> shift).collect();
                next_q.sort_unstable();
                next_q.dedup();
                fri_layer_opens.push(tree.open(layer_cw, *leaf_w, &next_q, 0));
                cur_q = next_q;
            }
            let proof = BlazeProof {
                row_evals: row_evals.clone(),
                u1_rep_val,
                online_root,
                outer_columns: outer_columns.clone(),
                outer_sc_msgs: outer_sc_msgs.clone(),
                u5_at_r5,
                acc2_sc_msgs: acc2_sc_msgs.clone(),
                u4_at_r4,
                u3_at_z3,
                acc1_sc_msgs: acc1_sc_msgs.clone(),
                u2_at_r2,
                perm: perm.clone(),
                basefold: BaseFoldProof {
                    batch_sc_msgs: batch_sc_msgs.clone(),
                    evals_at_rsc: forged_evals_at_rsc,
                    bf_sc_msgs: bf_sc_msgs.clone(),
                    fri_roots: fri_roots.clone(),
                    final_comb_eval,
                    terminal_codeword: terminal_codeword.clone(),
                    online_open,
                    perm_open,
                    offline_open,
                    fri_layer_opens,
                },
            };
            let pi_bytes = proof.pi_bytes();
            PcsProofBlob {
                inner: Box::new(proof),
                pi_bytes,
            }
        };

        // Strategy A: satisfy Step 5b sumcheck -> caught by `terminal_codeword` check.
        let err_a = pcs
            .verify(
                &cm,
                &point,
                fake_val,
                &build_forged_proof(sumcheck_matching_final),
                b"ctx",
            )
            .unwrap_err();
        assert!(
            err_a.contains("BaseFold terminal evaluation mismatch"),
            "unexpected Strategy A error: {err_a}"
        );

        // Strategy B: satisfy `terminal_codeword` -> caught by Step 5b sumcheck check.
        let err_b = pcs
            .verify(
                &cm,
                &point,
                fake_val,
                &build_forged_proof(true_final_comb_eval),
                b"ctx",
            )
            .unwrap_err();
        assert!(
            err_b.contains("BaseFold Step 5b sumcheck final claim mismatch"),
            "unexpected Strategy B error: {err_b}"
        );
    }
}
