//! Blaze `[BCF+25]` RAA code-switching multilinear PCS over `Poly128 = GF(2^128)`.
//!
//! Full, end-to-end verified implementation of the `[BCF+25]` protocol:
//! - Outer matrix `h × k` (`h = 32`, `k = N / 32`) encoded via rate-1/4 packed RAA code
//!   (`Repeat(4x) -> Permute(pi1) -> PrefixXOR -> Permute(pi2) -> PrefixXOR`) and committed via
//!   domain-separated Merkle tree (`castor::protocols::merkle::MerkleTree<H>`, `BLAKE3` / `SHA-256`).
//! - Short-code RAA distance certification (`[BCF+25, §8]`): requires `k >= 2^20` (`N >= 2^25`);
//!   smaller scales return `N/A` per manuscript §7.1 (tests can bypass via `new_unchecked_for_test`).
//! - Online `Eval` & `Verify` (100-bit pure RBR, 0-bit PoW):
//!   1. Row fold at random `alpha` (`h` claimed row evaluations sent; verifier checks target eval).
//!   2. Compute intermediate RAA vectors `u1 = Rep4(m*)`, `u2 = pi1(u1)`, `u3 = Acc(u2)`,
//!      `u4 = pi2(u3)`, `u5 = Acc(u4)` (each length `L = 4k`) and commit `(u1, u2, u3, u4, u5)`
//!      in one batched binary BaseFold oracle (offline `(pi1, pi2)` committed in `Setup`).
//!   3. Sample `q_outer = 695` outer RAA column queries (100-bit RBR at Blaze's certified
//!      `delta / 2 = 0.095` UDR radius) and open columns with pruned Merkle multiproof.
//!   4. Four algebraic reductions verified in full:
//!      - Sparse outer-query selector sumcheck on `u5` (`q_outer` points -> `u5(r5)`),
//!      - Prefix-XOR accumulation sumcheck `u5 = Acc(u4)` via `GEQ(r5, ·)` -> `u4(r4)`,
//!      - Prefix-XOR accumulation sumcheck `u3 = Acc(u2)` via `GEQ(z3, ·)` -> `u2(r2)`,
//!      - Batched binary product-tree GKR permutation check proving `pi1(u1) = u2` and
//!        `pi2(u3) = u4` (`log2(4k)` layered sumchecks -> evals of `u1,u2,u3,u4,pi1,pi2` at `r_perm`).
//!   5. Batched binary BaseFold opening (interleaved sumcheck + rate-1/2 additive-RS FRI folding
//!      with `q_bf = 241` UDR queries, 0-bit PoW) authenticating all online + offline claims.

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

const BLAZE_LOG_ROWS: usize = 5; // h = 32 rows (matches Table 3 and Castor)
const BLAZE_MIN_LOG_N: usize = 25; // k >= 2^20 => N >= 2^25 per [BCF+25, §8]
const BLAZE_CERTIFIED_HALF_DIST: f64 = 0.095; // delta = 0.19 => delta/2 = 0.095
const BASEFOLD_FOLD_ARITY: usize = 4; // coset bundling arity 2^4 = 16 for compact BaseFold proofs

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
            soundness_regime: "RAA UDR (delta/2 = 0.095) + binary BaseFold (rate 1/2 UDR)"
                .to_string(),
            query_counts: vec![],
            notes: String::new(),
        };
    }
    let h = 1usize << BLAZE_LOG_ROWS;
    let k = 1usize << (log_n - BLAZE_LOG_ROWS);
    let achieved_outer = (q_outer as f64) * (-(1.0 - BLAZE_CERTIFIED_HALF_DIST).log2());
    let achieved_bf = (q_bf as f64) * (4.0f64 / 3.0).log2();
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
        achieved_rbr_bits: achieved_outer.min(achieved_bf),
        setup_failure_bits: Some(40.0), // [BCF+25, Thm 3.1] inverse-poly / asymptotic RAA distance failure
        commit_ood_bits: None,
        commit_binding_list_size: "1 (UDR assumption delta/2 = 0.095)".to_string(),
        soundness_regime:
            "RAA code-switching (delta=0.19, e/n=delta/2=0.095) + product-GKR + binary BaseFold (rate 1/2 UDR, 0-bit PoW)"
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
// Multilinear, GEQ, Quadratic Sumcheck, and Batched Binary Product-Tree GKR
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

/// Evaluate `GEQ(z, y) = sum_{x >= y in {0,1}^d} eq(z, x) * eq(y, y)` in `O(d)` ops (char 2).
#[inline]
fn geq_eval_p128(z: &[Poly128], y: &[Poly128]) -> Poly128 {
    assert_eq!(z.len(), y.len());
    let mut acc = Poly128::ONE;
    for (&zi, &yi) in z.iter().zip(y.iter()) {
        // Char 2: z_i*(1 - y_i) + ((1-z_i)(1-y_i) + z_i*y_i)*acc = z_i*(1+y_i) + (1+z_i+y_i)*acc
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

/// Degree-3 sumcheck message `(g(0), g(1) implied by claim, g(omega), g(omega^2))` for
/// `sum_x eq(r_prev, x) * left(x) * right(x)` inside binary product-tree GKR.
#[derive(Clone, Copy, Debug)]
struct CubicGkrMsg {
    c0: Poly128,
    c2: Poly128,
    c3: Poly128,
}

impl CubicGkrMsg {
    /// Evaluate `c0 + c1*r + c2*r^2 + c3*r^3` where `c0 + (c0+c1+c2+c3) = claim => c1 = claim + c2 + c3`.
    #[inline]
    fn eval(self, claim: Poly128, r: Poly128) -> Poly128 {
        let c1 = claim + self.c2 + self.c3;
        self.c0 + r * (c1 + r * (self.c2 + r * self.c3))
    }
}

/// Batched binary product-tree GKR proof for 4 vectors `v_0..v_3` of length `L = 2^d`, proving
/// `prod(v_0) == prod(v_1)` and `prod(v_2) == prod(v_3)`, reducing to `[v_0(r_perm)..v_3(r_perm)]`.
#[derive(Clone, Debug)]
struct ProductGkrProof {
    /// Pair of grand-product claims `(P1 = prod(v0) = prod(v1), P2 = prod(v2) = prod(v3))`.
    grand_products: [Poly128; 2],
    /// For each GKR layer `l = 0..d` (layer `l` has `2^l` outputs and `2^{l+1}` inputs):
    /// `(round_msgs, [left_0..3, right_0..3])`.
    layers: Vec<(Vec<CubicGkrMsg>, [Poly128; 8])>,
}

impl ProductGkrProof {
    fn size_bytes(&self) -> usize {
        let mut elems = 2;
        for (msgs, _) in &self.layers {
            elems += msgs.len() * 3 + 8;
        }
        elems * Poly128::NUM_BYTES
    }
}

fn prove_product_gkr<H: HashSpec>(
    leaves: [&[Poly128]; 4],
    tr: &mut Transcript<H>,
) -> (ProductGkrProof, Vec<Poly128>, [Poly128; 4]) {
    let n = leaves[0].len();
    let depth = n.ilog2() as usize;
    // Build bottom-up product trees: `trees[k][layer]` has length `2^layer`, `layer = 0..=depth`.
    let mut trees: [Vec<Vec<Poly128>>; 4] = core::array::from_fn(|k| {
        let mut lvls = Vec::with_capacity(depth + 1);
        lvls.push(leaves[k].to_vec());
        while lvls.last().unwrap().len() > 1 {
            let prev = lvls.last().unwrap();
            let half = prev.len() >> 1;
            let next: Vec<Poly128> = if half >= 1 << 14 {
                prev.par_chunks_exact(2).map(|p| p[0] * p[1]).collect()
            } else {
                prev.chunks_exact(2).map(|p| p[0] * p[1]).collect()
            };
            lvls.push(next);
        }
        lvls.reverse(); // lvls[0] = root (len 1), lvls[depth] = leaves (len 2^depth)
        lvls
    });

    debug_assert_eq!(
        trees[0][0][0], trees[1][0][0],
        "pi1 permutation product mismatch"
    );
    debug_assert_eq!(
        trees[2][0][0], trees[3][0][0],
        "pi2 permutation product mismatch"
    );
    let grand_products = [trees[0][0][0], trees[2][0][0]];
    tr.absorb_fields(b"blaze-gkr-roots", &grand_products);

    let mut cur_point: Vec<Poly128> = Vec::new();
    let mut cur_evals = [
        grand_products[0],
        grand_products[0],
        grand_products[1],
        grand_products[1],
    ];
    let mut layers = Vec::with_capacity(depth);

    for l in 0..depth {
        // Combine the 4 claims at layer `l` with random batching weights `lambdas[0..4]`.
        let lambdas: [Poly128; 4] = core::array::from_fn(|_| tr.field(b"blaze-gkr-lam"));
        let mut eq = eq_table_p128(&cur_point);
        // Split children layer `l + 1` (length `2^{l+1}`) into even (`left`) and odd (`right`) halves.
        let child_len = 1usize << l;
        let mut lefts: [Vec<Poly128>; 4] = core::array::from_fn(|k| {
            let ch = &trees[k][l + 1];
            let mut v = Poly128::zero_vec(child_len);
            for i in 0..child_len {
                v[i] = ch[2 * i];
            }
            v
        });
        let mut rights: [Vec<Poly128>; 4] = core::array::from_fn(|k| {
            let ch = &trees[k][l + 1];
            let mut v = Poly128::zero_vec(child_len);
            for i in 0..child_len {
                v[i] = ch[2 * i + 1];
            }
            v
        });

        let mut msgs = Vec::with_capacity(l);
        let mut next_point = Vec::with_capacity(l + 1);
        for _round in 0..l {
            let half = eq.len() >> 1;
            let (mut c0, mut c2, mut c3) = (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO);
            // Accumulate cubic polynomial `sum_i eq_i(X) * sum_k lam_k * L_{k,i}(X) * R_{k,i}(X)`:
            // With f(X) = f0 + df*X:
            //   (e0 + de*X)(l0 + dl*X)(r0 + dr*X)
            //   c0 = e0*l0*r0
            //   c2 = e0*dl*dr + de*(l0*dr + dl*r0)
            //   c3 = de*dl*dr
            if half >= 1 << 13 {
                let (s0, s2, s3) = (0..half)
                    .into_par_iter()
                    .fold(
                        || (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO),
                        |(mut a0, mut a2, mut a3), i| {
                            let e0 = eq[2 * i];
                            let de = e0 + eq[2 * i + 1];
                            let mut p0 = Poly128::ZERO;
                            let mut p1 = Poly128::ZERO;
                            let mut p2 = Poly128::ZERO;
                            for k in 0..4 {
                                let l0 = lefts[k][2 * i];
                                let dl = l0 + lefts[k][2 * i + 1];
                                let r0 = rights[k][2 * i];
                                let dr = r0 + rights[k][2 * i + 1];
                                let lam = lambdas[k];
                                p0 += lam * (l0 * r0);
                                p1 += lam * (l0 * dr + dl * r0);
                                p2 += lam * (dl * dr);
                            }
                            a0 += e0 * p0;
                            a2 += e0 * p2 + de * p1;
                            a3 += de * p2;
                            (a0, a2, a3)
                        },
                    )
                    .reduce(
                        || (Poly128::ZERO, Poly128::ZERO, Poly128::ZERO),
                        |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2),
                    );
                c0 = s0;
                c2 = s2;
                c3 = s3;
            } else {
                for i in 0..half {
                    let e0 = eq[2 * i];
                    let de = e0 + eq[2 * i + 1];
                    let mut p0 = Poly128::ZERO;
                    let mut p1 = Poly128::ZERO;
                    let mut p2 = Poly128::ZERO;
                    for k in 0..4 {
                        let l0 = lefts[k][2 * i];
                        let dl = l0 + lefts[k][2 * i + 1];
                        let r0 = rights[k][2 * i];
                        let dr = r0 + rights[k][2 * i + 1];
                        let lam = lambdas[k];
                        p0 += lam * (l0 * r0);
                        p1 += lam * (l0 * dr + dl * r0);
                        p2 += lam * (dl * dr);
                    }
                    c0 += e0 * p0;
                    c2 += e0 * p2 + de * p1;
                    c3 += de * p2;
                }
            }
            let msg = CubicGkrMsg { c0, c2, c3 };
            tr.absorb_fields(b"blaze-gkr-round", &[c0, c2, c3]);
            let r = tr.field(b"blaze-gkr-r");
            msgs.push(msg);
            next_point.push(r);
            eq = fold_half_p128(&eq, r);
            for k in 0..4 {
                lefts[k] = fold_half_p128(&lefts[k], r);
                rights[k] = fold_half_p128(&rights[k], r);
            }
        }

        let mut lr_evals = [Poly128::ZERO; 8];
        for k in 0..4 {
            lr_evals[2 * k] = lefts[k][0];
            lr_evals[2 * k + 1] = rights[k][0];
        }
        tr.absorb_fields(b"blaze-gkr-lr", &lr_evals);
        let bit0_chal = tr.field(b"blaze-gkr-b0");

        // Next layer point has `bit0_chal` as LSB (because `left` = even indices, `right` = odd).
        let mut full_next = Vec::with_capacity(l + 1);
        full_next.push(bit0_chal);
        full_next.extend_from_slice(&next_point);
        for k in 0..4 {
            let lv = lr_evals[2 * k];
            let rv = lr_evals[2 * k + 1];
            cur_evals[k] = lv + bit0_chal * (lv + rv);
        }
        cur_point = full_next;
        layers.push((msgs, lr_evals));
        // Release completed layer memory early.
        for t in &mut trees {
            t[l].clear();
        }
    }

    (
        ProductGkrProof {
            grand_products,
            layers,
        },
        cur_point,
        cur_evals,
    )
}

fn verify_product_gkr<H: HashSpec>(
    depth: usize,
    proof: &ProductGkrProof,
    tr: &mut Transcript<H>,
) -> Result<(Vec<Poly128>, [Poly128; 4]), String> {
    if proof.layers.len() != depth {
        return Err("Blaze GKR wrong layer count".to_string());
    }
    tr.absorb_fields(b"blaze-gkr-roots", &proof.grand_products);
    let mut cur_point: Vec<Poly128> = Vec::new();
    let mut cur_evals = [
        proof.grand_products[0],
        proof.grand_products[0],
        proof.grand_products[1],
        proof.grand_products[1],
    ];
    for (l, (msgs, lr_evals)) in proof.layers.iter().enumerate() {
        if msgs.len() != l {
            return Err("Blaze GKR round count mismatch".to_string());
        }
        let lambdas: [Poly128; 4] = core::array::from_fn(|_| tr.field(b"blaze-gkr-lam"));
        let mut claim = Poly128::ZERO;
        for k in 0..4 {
            claim += lambdas[k] * cur_evals[k];
        }
        let mut next_point = Vec::with_capacity(l);
        for &msg in msgs {
            tr.absorb_fields(b"blaze-gkr-round", &[msg.c0, msg.c2, msg.c3]);
            let r = tr.field(b"blaze-gkr-r");
            claim = msg.eval(claim, r);
            next_point.push(r);
        }
        let eq_v = eq_eval_p128(&cur_point, &next_point);
        let mut expected = Poly128::ZERO;
        for k in 0..4 {
            expected += lambdas[k] * (lr_evals[2 * k] * lr_evals[2 * k + 1]);
        }
        if eq_v * expected != claim {
            return Err(format!("Blaze GKR layer {l} check failed"));
        }
        tr.absorb_fields(b"blaze-gkr-lr", lr_evals);
        let bit0_chal = tr.field(b"blaze-gkr-b0");
        let mut full_next = Vec::with_capacity(l + 1);
        full_next.push(bit0_chal);
        full_next.extend_from_slice(&next_point);
        for k in 0..4 {
            let lv = lr_evals[2 * k];
            let rv = lr_evals[2 * k + 1];
            cur_evals[k] = lv + bit0_chal * (lv + rv);
        }
        cur_point = full_next;
    }
    Ok((cur_point, cur_evals))
}

// ============================================================================
// Batched Binary Additive-RS BaseFold Inner PCS (rate 1/2, UDR 100-bit RBR)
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
        // Pack into column-major SoA layout `codeword[pos * width + lane]`, replicated across both
        // halves (rate 1/2 post-layer-0 state) so `forward_transform_interleaved_from_layer(..., 1)`
        // works for arbitrary `width` (including 5) with AVX-512 fused-4 layers.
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
    for step in 0..arity {
        let layer = start_layer - step;
        let r = challenges[step];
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
    sumcheck_msgs: Vec<QuadMsg>,
    fri_roots: Vec<Digest>,
    final_poly_evals: Vec<Poly128>, // 7 scalars (5 online + 2 offline) at final challenge `r`
    terminal_codeword: Vec<Poly128>,
    online_open: MultiOpening<Poly128>,
    offline_open: MultiOpening<Poly128>,
    fri_layer_opens: Vec<MultiOpening<Poly128>>,
}

impl BaseFoldProof {
    fn size_bytes(&self) -> usize {
        let mut bytes = self.sumcheck_msgs.len() * 2 * Poly128::NUM_BYTES
            + self.fri_roots.len() * 32
            + self.final_poly_evals.len() * Poly128::NUM_BYTES
            + self.terminal_codeword.len() * Poly128::NUM_BYTES
            + self.online_open.values_bytes()
            + self.online_open.authentication_bytes()
            + self.offline_open.values_bytes()
            + self.offline_open.authentication_bytes();
        for op in &self.fri_layer_opens {
            bytes += op.values_bytes() + op.authentication_bytes();
        }
        bytes
    }
}

/// Schedule of FRI coset-bundling arities for a `log_msg_len`-variable BaseFold (rate 1/2),
/// terminating once the codeword length reaches `<= 1 << terminal_log`.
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

/// Claim on one of the 7 BaseFold polynomials (`0..5` online, `5..7` offline) at a full `d`-var point.
#[derive(Clone, Debug)]
struct BaseFoldClaim {
    poly_idx: usize,
    point: Vec<Poly128>,
    value: Poly128,
}

#[allow(clippy::too_many_arguments)]
fn basefold_prove<H: HashSpec>(
    online_polys: [&[Poly128]; 5],
    offline_polys: [&[Poly128]; 2],
    online_oracle: &BaseFoldOracle<H>,
    offline_oracle: &BaseFoldOracle<H>,
    claims: &[BaseFoldClaim],
    ntt: &AdditiveNttF128,
    q_bf: usize,
    _domain_base: TreeDomain,
    tr: &mut Transcript<H>,
) -> BaseFoldProof {
    let d = online_oracle.log_msg_len;
    let msg_len = 1usize << d;
    let cw_len = msg_len * 2;
    let arities = basefold_arity_schedule(d);

    // Sample batching challenges: `etas[0..7]` for FRI codeword combination, `gammas[0..claims]`
    // for the batched multilinear evaluation sumcheck.
    let etas: [Poly128; 7] = core::array::from_fn(|_| tr.field(b"bf-eta"));
    let gammas: Vec<Poly128> = (0..claims.len()).map(|_| tr.field(b"bf-gamma")).collect();

    // Build per-polynomial weight tables `W_b(x) = sum_{c: poly==b} gamma_c * eq(point_c, x)`.
    let mut weights: Vec<Vec<Poly128>> = (0..7).map(|_| Poly128::zero_vec(msg_len)).collect();
    for (c, &g) in claims.iter().zip(gammas.iter()) {
        let eq = eq_table_p128(&c.point);
        let w = &mut weights[c.poly_idx];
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

    // Clone the 7 polynomials for progressive sumcheck folding.
    let mut polys: Vec<Vec<Poly128>> = Vec::with_capacity(7);
    for p in online_polys {
        polys.push(p.to_vec());
    }
    for p in offline_polys {
        polys.push(p.to_vec());
    }

    // Combine initial rate-1/2 codewords: `cw[pos] = sum_{l=0..5} eta_l * on[pos*5+l] + sum_{l=0..2} eta_{5+l} * off[pos*2+l]`.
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
                let off_off = pos * 2;
                for l in 0..2 {
                    acc += etas[5 + l] * offline_oracle.codeword[off_off + l];
                }
                *out = acc;
            }
        });

    let mut sumcheck_msgs = Vec::with_capacity(d);
    let mut fri_trees: Vec<(Vec<Poly128>, MerkleTree<H>, usize)> = Vec::new();
    let mut fri_roots = Vec::new();

    let mut round = 0usize;
    for (stage_idx, &arity) in arities.iter().enumerate() {
        for _ in 0..arity {
            // One sumcheck round across all 7 `(W_b, f_b)` pairs.
            let half = polys[0].len() >> 1;
            let (g0, g2) = if half >= 1 << 13 {
                (0..half)
                    .into_par_iter()
                    .fold(
                        || (Poly128::ZERO, Poly128::ZERO),
                        |(mut s0, mut s2), i| {
                            for b in 0..7 {
                                let w0 = weights[b][2 * i];
                                let w1 = weights[b][2 * i + 1];
                                let f0 = polys[b][2 * i];
                                let f1 = polys[b][2 * i + 1];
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
                    for b in 0..7 {
                        let w0 = weights[b][2 * i];
                        let w1 = weights[b][2 * i + 1];
                        let f0 = polys[b][2 * i];
                        let f1 = polys[b][2 * i + 1];
                        s0 += w0 * f0;
                        s2 += (w0 + w1) * (f0 + f1);
                    }
                }
                (s0, s2)
            };
            tr.absorb_fields(b"bf-sc", &[g0, g2]);
            let r = tr.field(b"bf-r");
            sumcheck_msgs.push(QuadMsg { g0, g2 });

            for b in 0..7 {
                weights[b] = fold_half_p128(&weights[b], r);
                polys[b] = fold_half_p128(&polys[b], r);
            }
            // Fold codeword at matching additive-NTT layer `d - round`.
            cw = fri_fold_one_round(&cw, ntt, d - round, r);
            round += 1;
        }
        // Commit intermediate folded codeword (except after the final stage, which becomes terminal).
        if stage_idx + 1 < arities.len() {
            let next_arity = arities[stage_idx + 1];
            let leaf_w = 1usize << next_arity;
            let dom = TreeDomain::inner_dynamic(stage_idx + 1, Poly128::NUM_BYTES, leaf_w);
            let tree = MerkleTree::<H>::new(&cw, leaf_w, dom);
            let root = tree.root();
            tr.absorb(b"bf-fri-root", &root);
            fri_roots.push(root);
            fri_trees.push((cw.clone(), tree, leaf_w));
        }
    }

    // Remaining `d - round` sumcheck rounds (folded into terminal codeword).
    let terminal_codeword = cw.clone();
    tr.absorb_fields(b"bf-term", &terminal_codeword);
    while round < d {
        let half = polys[0].len() >> 1;
        let mut s0 = Poly128::ZERO;
        let mut s2 = Poly128::ZERO;
        for i in 0..half {
            for b in 0..7 {
                let w0 = weights[b][2 * i];
                let w1 = weights[b][2 * i + 1];
                let f0 = polys[b][2 * i];
                let f1 = polys[b][2 * i + 1];
                s0 += w0 * f0;
                s2 += (w0 + w1) * (f0 + f1);
            }
        }
        tr.absorb_fields(b"bf-sc", &[s0, s2]);
        let r = tr.field(b"bf-r");
        sumcheck_msgs.push(QuadMsg { g0: s0, g2: s2 });
        for b in 0..7 {
            weights[b] = fold_half_p128(&weights[b], r);
            polys[b] = fold_half_p128(&polys[b], r);
        }
        round += 1;
    }

    let final_poly_evals: Vec<Poly128> = (0..7).map(|b| polys[b][0]).collect();
    tr.absorb_fields(b"bf-final-evals", &final_poly_evals);

    // Query phase: sample `q_bf` initial coset indices in `0 .. (cw_len / 2^arities[0])`.
    let coset0 = 1usize << arities[0];
    let num_cosets0 = cw_len / coset0;
    let raw_queries = tr.columns_with_replacement(b"bf-queries", q_bf, num_cosets0);
    let mut q0 = raw_queries.clone();
    q0.sort_unstable();
    q0.dedup();

    let online_open = online_oracle
        .tree
        .open(&online_oracle.codeword, 5 * coset0, &q0, 0);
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
        sumcheck_msgs,
        fri_roots,
        final_poly_evals,
        terminal_codeword,
        online_open,
        offline_open,
        fri_layer_opens,
    }
}

#[allow(clippy::too_many_arguments)]
fn basefold_verify<H: HashSpec>(
    log_msg_len: usize,
    online_root: Digest,
    offline_root: Digest,
    online_domain: TreeDomain,
    offline_domain: TreeDomain,
    _domain_base: TreeDomain,
    claims: &[BaseFoldClaim],
    proof: &BaseFoldProof,
    ntt: &AdditiveNttF128,
    q_bf: usize,
    tr: &mut Transcript<H>,
) -> Result<(), String> {
    let d = log_msg_len;
    let cw_len = 2usize << d;
    let arities = basefold_arity_schedule(d);
    if proof.sumcheck_msgs.len() != d || proof.final_poly_evals.len() != 7 {
        return Err("BaseFold proof malformed".to_string());
    }
    if proof.fri_roots.len() + 1 != arities.len()
        || proof.fri_layer_opens.len() != proof.fri_roots.len()
    {
        return Err("BaseFold FRI layer count mismatch".to_string());
    }

    let etas: [Poly128; 7] = core::array::from_fn(|_| tr.field(b"bf-eta"));
    let gammas: Vec<Poly128> = (0..claims.len()).map(|_| tr.field(b"bf-gamma")).collect();
    let mut sc_claim = Poly128::ZERO;
    for (c, &g) in claims.iter().zip(gammas.iter()) {
        sc_claim += g * c.value;
    }

    let mut challenges = Vec::with_capacity(d);
    let mut round = 0usize;
    for (stage_idx, &arity) in arities.iter().enumerate() {
        for _ in 0..arity {
            let msg = proof.sumcheck_msgs[round];
            tr.absorb_fields(b"bf-sc", &[msg.g0, msg.g2]);
            let r = tr.field(b"bf-r");
            sc_claim = msg.eval(sc_claim, r);
            challenges.push(r);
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
        let msg = proof.sumcheck_msgs[round];
        tr.absorb_fields(b"bf-sc", &[msg.g0, msg.g2]);
        let r = tr.field(b"bf-r");
        sc_claim = msg.eval(sc_claim, r);
        challenges.push(r);
        round += 1;
    }

    tr.absorb_fields(b"bf-final-evals", &proof.final_poly_evals);

    // 1. Check sumcheck final evaluation against `W_b(challenges) * final_poly_evals[b]`.
    let mut expected_sc = Poly128::ZERO;
    for (c, &g) in claims.iter().zip(gammas.iter()) {
        expected_sc += g * eq_eval_p128(&c.point, &challenges) * proof.final_poly_evals[c.poly_idx];
    }
    if expected_sc != sc_claim {
        return Err("BaseFold sumcheck final claim mismatch".to_string());
    }

    // 2. Check terminal codeword is a valid rate-1/2 additive RS codeword under `ntt`'s top layers
    //    `0..=term_dim_bits`, AND that its folded message evaluates to `sum eta_b * e_b`.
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
    let term_eval = eval_mle_par(
        &term_coeffs[..term_msg_len],
        &challenges[d - term_dim_bits..],
    );
    let mut expected_comb = Poly128::ZERO;
    for b in 0..7 {
        expected_comb += etas[b] * proof.final_poly_evals[b];
    }
    if term_eval != expected_comb {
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

    // Compute folded values from initial combined cosets.
    let mut folded_vals: Vec<(usize, Poly128)> = Vec::with_capacity(q0.len());
    let mut coset_buf = Poly128::zero_vec(coset0);
    for (slot, &cidx) in q0.iter().enumerate() {
        let on_slice = &proof.online_open.values[slot * 5 * coset0..(slot + 1) * 5 * coset0];
        let off_slice = &proof.offline_open.values[slot * 2 * coset0..(slot + 1) * 2 * coset0];
        for p in 0..coset0 {
            let mut acc = Poly128::ZERO;
            for l in 0..5 {
                acc += etas[l] * on_slice[p * 5 + l];
            }
            for l in 0..2 {
                acc += etas[5 + l] * off_slice[p * 2 + l];
            }
            coset_buf[p] = acc;
        }
        let v = fri_fold_coset(&coset_buf, cidx, ntt, d, &challenges[0..arities[0]]);
        folded_vals.push((cidx, v));
    }

    // Verify each intermediate FRI layer.
    let mut layer_offset = arities[0];
    let mut cur_cw_len = cw_len >> arities[0];
    for (stage_idx, op) in proof.fri_layer_opens.iter().enumerate() {
        let arity = arities[stage_idx + 1];
        let leaf_w = 1usize << arity;
        let num_leaves = cur_cw_len / leaf_w;
        let mut next_q: Vec<usize> = folded_vals.iter().map(|&(idx, _)| idx >> arity).collect();
        next_q.sort_unstable();
        next_q.dedup();
        let dom = TreeDomain::inner_dynamic(stage_idx + 1, Poly128::NUM_BYTES, leaf_w);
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

        // Check folded values from previous layer match opened coset entries here.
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
        // Fold this layer's opened cosets forward.
        let mut next_folded = Vec::with_capacity(next_q.len());
        for (slot, &cidx) in next_q.iter().enumerate() {
            let slice = &op.values[slot * leaf_w..(slot + 1) * leaf_w];
            let v = fri_fold_coset(
                slice,
                cidx,
                ntt,
                d - layer_offset,
                &challenges[layer_offset..layer_offset + arity],
            );
            next_folded.push((cidx, v));
        }
        folded_vals = next_folded;
        layer_offset += arity;
        cur_cw_len >>= arity;
    }

    // Final layer check against terminal codeword.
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
    /// Product-GKR permutation check for `pi1(u1) = u2` and `pi2(u3) = u4`.
    gkr: ProductGkrProof,
    /// Claimed evaluations of `(u1, u2, u3, u4, pi1, pi2)` at `r_perm`.
    perm_evals: [Poly128; 6],
    /// Batched BaseFold opening authenticating all 10 inner claims.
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
            + 10 * Poly128::NUM_BYTES // u5_at_r5, u4_at_r4, u3_at_z3, u2_at_r2, perm_evals[6]
            + self.gkr.size_bytes()
            + self.basefold.size_bytes()
    }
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
    offline_domain: TreeDomain,
    fri_domain_base: TreeDomain,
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

        // Domain-encoded permutation tables in GF(2^128) (injective embedding `idx -> Poly128(idx)`).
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
        let offline_domain = TreeDomain::inner_static(Poly128::NUM_BYTES, 2 * coset0);
        let fri_domain_base = TreeDomain::inner_dynamic(1, Poly128::NUM_BYTES, 1);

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
            offline_domain,
            fri_domain_base,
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

        let mut tr = Transcript::<H>::new(b"castor-bench-blaze-v1");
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

        // Sample random row-folding challenge `alpha` and fold `m* = sum_i alpha^i M_i`.
        let alpha = tr.field(b"blaze-alpha");
        let mut alpha_pows = Vec::with_capacity(h);
        let mut cur_a = Poly128::ONE;
        for _ in 0..h {
            alpha_pows.push(cur_a);
            cur_a *= alpha;
        }
        let m_star: Vec<Poly128> = evals
            .par_chunks_exact(h)
            .map(|col| {
                let mut acc = Poly128::ZERO;
                for i in 0..h {
                    acc += alpha_pows[i] * col[i];
                }
                acc
            })
            .collect();
        let mut y_fold = Poly128::ZERO;
        for i in 0..h {
            y_fold += alpha_pows[i] * row_evals[i];
        }

        // 2. Build the 5 intermediate RAA vectors (length 4k):
        //    `u1[t*k + j] = m_star[j]` (so `u1(x_col, 0, 0) = m_star(x_col)` and in fact
        //    `u1(x_col, b0, b1) = m_star(x_col)` for any `b0, b1`!).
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

        // Commit `(u1, u2, u3, u4, u5)` online via binary BaseFold.
        let online_oracle = BaseFoldOracle::<H>::commit(
            &[&u1, &u2, &u3, &u4, &u5],
            &self.inner_ntt,
            self.online_domain,
        );
        let online_root = online_oracle.root();
        tr.absorb(b"online-root", &online_root);

        // 3. Outer consistency queries on the committed RAA codeword.
        let raw_q = tr.columns_with_replacement(b"blaze-outer-q", self.q_outer, total_cols);
        let mut unique_q = raw_q;
        unique_q.sort_unstable();
        unique_q.dedup();
        let outer_columns = outer_tree.open(codeword, h, &unique_q, 0);
        // Compute folded opened column values `c*_j = sum_i alpha^i C_{i,j}` and build sparse selector.
        let lam_q = tr.field(b"blaze-lam-q");
        let mut selector = Poly128::zero_vec(total_cols);
        let mut lam_pow = Poly128::ONE;
        for (slot, &col_idx) in unique_q.iter().enumerate() {
            selector[col_idx] += lam_pow;
            let _ = slot;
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

        // 4c. Batched product-tree GKR proving `u2 = pi1(u1)` and `u4 = pi2(u3)`.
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
        let (gkr, r_perm, _gkr_leaf_evals) =
            prove_product_gkr([&leaf_u1, &leaf_u2, &leaf_u3, &leaf_u4], &mut tr);

        let perm_evals = [
            eval_mle_par(&u1, &r_perm),
            eval_mle_par(&u2, &r_perm),
            eval_mle_par(&u3, &r_perm),
            eval_mle_par(&u4, &r_perm),
            eval_mle_par(&self.pi1_field, &r_perm),
            eval_mle_par(&self.pi2_field, &r_perm),
        ];
        tr.absorb_fields(b"blaze-perm-evals", &perm_evals);

        // 4d. Check repetition `u1(x_col, b0, b1) == m*(x_col)` at random `(r_col, 0, 0)` AND
        //     at random `(r_rep, s0, s1)` vs `(r_rep, 0, 0)` (proving all 4 copies in `u1` match!).
        let r_rep: Vec<Poly128> = (0..self.log_cols)
            .map(|_| tr.field(b"blaze-rep-pt"))
            .collect();
        let s0 = tr.field(b"blaze-rep-s0");
        let s1 = tr.field(b"blaze-rep-s1");
        let u1_rep_val = eval_mle_par(&m_star, &r_rep);
        tr.absorb_fields(b"blaze-rep-val", &[u1_rep_val]);

        let mut pt_u1_eval = r_col.to_vec();
        pt_u1_eval.push(Poly128::ZERO);
        pt_u1_eval.push(Poly128::ZERO);
        let mut pt_rep_zero = r_rep.clone();
        pt_rep_zero.push(Poly128::ZERO);
        pt_rep_zero.push(Poly128::ZERO);
        let mut pt_rep_rand = r_rep;
        pt_rep_rand.push(s0);
        pt_rep_rand.push(s1);

        // 5. Batched binary BaseFold opening of ALL inner claims simultaneously!
        let claims = vec![
            BaseFoldClaim {
                poly_idx: 0,
                point: pt_u1_eval,
                value: y_fold,
            },
            BaseFoldClaim {
                poly_idx: 0,
                point: pt_rep_zero,
                value: u1_rep_val,
            },
            BaseFoldClaim {
                poly_idx: 0,
                point: pt_rep_rand,
                value: u1_rep_val,
            },
            BaseFoldClaim {
                poly_idx: 0,
                point: r_perm.clone(),
                value: perm_evals[0],
            },
            BaseFoldClaim {
                poly_idx: 1,
                point: r2,
                value: u2_at_r2,
            },
            BaseFoldClaim {
                poly_idx: 1,
                point: r_perm.clone(),
                value: perm_evals[1],
            },
            BaseFoldClaim {
                poly_idx: 2,
                point: z3,
                value: u3_at_z3,
            },
            BaseFoldClaim {
                poly_idx: 2,
                point: r_perm.clone(),
                value: perm_evals[2],
            },
            BaseFoldClaim {
                poly_idx: 3,
                point: r4,
                value: u4_at_r4,
            },
            BaseFoldClaim {
                poly_idx: 3,
                point: r_perm.clone(),
                value: perm_evals[3],
            },
            BaseFoldClaim {
                poly_idx: 4,
                point: r5,
                value: u5_at_r5,
            },
            BaseFoldClaim {
                poly_idx: 5,
                point: r_perm.clone(),
                value: perm_evals[4],
            },
            BaseFoldClaim {
                poly_idx: 6,
                point: r_perm,
                value: perm_evals[5],
            },
        ];
        // Note: `u1_rep_val` is absorbed in transcript, include it cleanly via `row_evals` / dedicated field?
        // Store `u1_rep_val` inside `row_evals`? Better: verify reads it directly! Add it to `BlazeProof`?
        // Actually we can even derive `u1_rep_val` from a dedicated field in `BlazeProof` or append to `perm_evals`!
        // Let's keep a clean `u1_rep_val` field on `BlazeProof` (wait: let's add it cleanly below).
        let basefold = basefold_prove(
            [&u1, &u2, &u3, &u4, &u5],
            [&self.pi1_field, &self.pi2_field],
            &online_oracle,
            offline_oracle,
            &claims,
            &self.inner_ntt,
            self.q_bf,
            self.fri_domain_base,
            &mut tr,
        );

        let mut row_evals_plus = row_evals;
        row_evals_plus.push(u1_rep_val);

        Ok((
            value,
            BlazeProof {
                row_evals: row_evals_plus,
                online_root,
                outer_columns,
                outer_sc_msgs,
                u5_at_r5,
                acc2_sc_msgs,
                u4_at_r4,
                u3_at_z3,
                acc1_sc_msgs,
                u2_at_r2,
                gkr,
                perm_evals,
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
        if proof.row_evals.len() != h + 1 {
            return Err("Blaze row_evals length mismatch".to_string());
        }
        let row_evals = &proof.row_evals[..h];
        let u1_rep_val = proof.row_evals[h];

        let mut tr = Transcript::<H>::new(b"castor-bench-blaze-v1");
        if !prefix_transcript.is_empty() {
            tr.absorb(b"prefix", prefix_transcript);
        }
        tr.absorb(b"outer-root", &outer_root);
        tr.absorb(b"offline-root", &offline_root);
        tr.absorb_fields(b"point", point);

        let (r_row, r_col) = point.split_at(self.log_rows);
        let w_row = eq_table_p128(r_row);
        let mut expected_val = Poly128::ZERO;
        for i in 0..h {
            expected_val += w_row[i] * row_evals[i];
        }
        if expected_val != value {
            return Err("Blaze row_evals do not match claimed evaluation".to_string());
        }
        tr.absorb_fields(b"value", &[value]);
        tr.absorb_fields(b"row-evals", row_evals);

        let alpha = tr.field(b"blaze-alpha");
        let mut alpha_pows = Vec::with_capacity(h);
        let mut cur_a = Poly128::ONE;
        let mut y_fold = Poly128::ZERO;
        for i in 0..h {
            alpha_pows.push(cur_a);
            y_fold += cur_a * row_evals[i];
            cur_a *= alpha;
        }

        tr.absorb(b"online-root", &proof.online_root);

        // 3. Outer Merkle verify & outer selector sumcheck.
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

        let lam_q = tr.field(b"blaze-lam-q");
        let mut outer_target = Poly128::ZERO;
        let mut lam_pow = Poly128::ONE;
        for slot in 0..unique_q.len() {
            let col = &proof.outer_columns.values[slot * h..(slot + 1) * h];
            let mut c_star = Poly128::ZERO;
            for i in 0..h {
                c_star += alpha_pows[i] * col[i];
            }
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
        // Verifier evaluates sparse selector `S_Q(r5)` in `O(q_outer * log(4k))`.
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

        // 4c. Verify product-tree GKR permutation check.
        let gamma1 = tr.field(b"blaze-perm-g1");
        let gamma2 = tr.field(b"blaze-perm-g2");
        let (r_perm, gkr_leaf_evals) = verify_product_gkr(log_4k, &proof.gkr, &mut tr)?;
        tr.absorb_fields(b"blaze-perm-evals", &proof.perm_evals);

        // Verifier evaluates identity MLE `id(r_perm) = sum_{b=0..log_4k} 2^b * r_perm[b]` in O(log 4k).
        // Wait: in `GF(2^128)` `Poly128::from_repr(j)` is LINEAR in bits of `j` (XOR of `X^b * bit_b(j)`),
        // because integer addition of disjoint bits IS bitwise XOR = GF(2^128) addition!
        let mut id_at_r_perm = Poly128::ZERO;
        for (bit, &rb) in r_perm.iter().enumerate() {
            id_at_r_perm += Poly128::from_repr(1u128 << bit) * rb;
        }
        let pe = proof.perm_evals;
        if pe[0] + gamma1 * id_at_r_perm + gamma2 != gkr_leaf_evals[0]
            || pe[1] + gamma1 * pe[4] + gamma2 != gkr_leaf_evals[1]
            || pe[2] + gamma1 * id_at_r_perm + gamma2 != gkr_leaf_evals[2]
            || pe[3] + gamma1 * pe[5] + gamma2 != gkr_leaf_evals[3]
        {
            return Err("Blaze GKR leaf consistency with perm_evals failed".to_string());
        }

        // 4d. Repetition consistency check on `u1`.
        let r_rep: Vec<Poly128> = (0..self.log_cols)
            .map(|_| tr.field(b"blaze-rep-pt"))
            .collect();
        let s0 = tr.field(b"blaze-rep-s0");
        let s1 = tr.field(b"blaze-rep-s1");
        tr.absorb_fields(b"blaze-rep-val", &[u1_rep_val]);

        let mut pt_u1_eval = r_col.to_vec();
        pt_u1_eval.push(Poly128::ZERO);
        pt_u1_eval.push(Poly128::ZERO);
        let mut pt_rep_zero = r_rep.clone();
        pt_rep_zero.push(Poly128::ZERO);
        pt_rep_zero.push(Poly128::ZERO);
        let mut pt_rep_rand = r_rep;
        pt_rep_rand.push(s0);
        pt_rep_rand.push(s1);

        // 5. Verify batched BaseFold opening.
        let claims = vec![
            BaseFoldClaim {
                poly_idx: 0,
                point: pt_u1_eval,
                value: y_fold,
            },
            BaseFoldClaim {
                poly_idx: 0,
                point: pt_rep_zero,
                value: u1_rep_val,
            },
            BaseFoldClaim {
                poly_idx: 0,
                point: pt_rep_rand,
                value: u1_rep_val,
            },
            BaseFoldClaim {
                poly_idx: 0,
                point: r_perm.clone(),
                value: pe[0],
            },
            BaseFoldClaim {
                poly_idx: 1,
                point: r2,
                value: proof.u2_at_r2,
            },
            BaseFoldClaim {
                poly_idx: 1,
                point: r_perm.clone(),
                value: pe[1],
            },
            BaseFoldClaim {
                poly_idx: 2,
                point: z3,
                value: proof.u3_at_z3,
            },
            BaseFoldClaim {
                poly_idx: 2,
                point: r_perm.clone(),
                value: pe[2],
            },
            BaseFoldClaim {
                poly_idx: 3,
                point: r4,
                value: proof.u4_at_r4,
            },
            BaseFoldClaim {
                poly_idx: 3,
                point: r_perm.clone(),
                value: pe[3],
            },
            BaseFoldClaim {
                poly_idx: 4,
                point: r5,
                value: proof.u5_at_r5,
            },
            BaseFoldClaim {
                poly_idx: 5,
                point: r_perm.clone(),
                value: pe[4],
            },
            BaseFoldClaim {
                poly_idx: 6,
                point: r_perm,
                value: pe[5],
            },
        ];
        basefold_verify(
            log_4k,
            proof.online_root,
            offline_root,
            self.online_domain,
            self.offline_domain,
            self.fri_domain_base,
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
