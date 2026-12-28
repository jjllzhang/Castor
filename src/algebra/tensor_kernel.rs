//! Tensor kernels and L1-resident Algorithm-1 top-down selector table builder for QA transforms.

use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::{
    ChallengeField as F,
    algebra::{fields::BinaryField, qa::transpose_inverse_transform},
    buffer::{assume_init_vec, fill_uninit_slice, huge_uninit_vec},
};

/// Multilinear extension of the forward QA transform matrix `F = F_2^{\otimes \mu_2}`.
pub fn forward_kernel(output: &[F], input: &[F]) -> F {
    assert_eq!(output.len(), input.len());
    output
        .iter()
        .zip(input)
        .map(|(&x, &y)| F::ONE + (F::OMEGA2 + x) * y)
        .product()
}

/// Multilinear extension of the inverse QA transform matrix `F^{-1} = (F_2^{-1})^{\otimes \mu_2}` (eq. 5.4).
pub fn inverse_kernel(output: &[F], input: &[F]) -> F {
    assert_eq!(output.len(), input.len());
    output
        .iter()
        .zip(input)
        .map(|(&x, &y)| F::OMEGA2 + x.mul_omega() + (F::ONE + x) * y)
        .product()
}

pub(crate) fn inverse_factors(output: &[F]) -> Vec<[F; 2]> {
    output
        .iter()
        .map(|&x| {
            let low = F::OMEGA2 + x.mul_omega();
            [low, low + F::ONE + x]
        })
        .collect()
}

/// Add `∑_p weights[p] * F_inv~(points[p], ·)` into `h0` (length `1 << log_cols`) in
/// L1-resident parallel passes (batched in groups of 8 points for cache locality).
pub(crate) fn add_scaled_inverse_kernels(h0: &mut [F], points: &[&[F]], weights: &[F]) {
    assert_eq!(points.len(), weights.len());
    if points.is_empty() {
        return;
    }
    let n = h0.len();
    assert!(n.is_power_of_two());
    let log_cols = n.ilog2() as usize;
    for p in points {
        assert_eq!(p.len(), log_cols);
    }

    const BATCH: usize = 8;
    for (pts_chunk, w_chunk) in points.chunks(BATCH).zip(weights.chunks(BATCH)) {
        add_scaled_inverse_kernels_batch(h0, pts_chunk, w_chunk, log_cols);
    }
}

fn add_scaled_inverse_kernels_batch(h0: &mut [F], points: &[&[F]], weights: &[F], log_cols: usize) {
    let n = h0.len();
    let inner_bits = log_cols.min(9);
    let inner_len = 1usize << inner_bits;
    let num_tiles = n / inner_len;

    let inner_tables: Vec<Vec<F>> = points
        .iter()
        .map(|p| crate::algebra::multilinear::tensor_product(&inverse_factors(&p[..inner_bits])))
        .collect();
    let outer_tables: Vec<Vec<F>> = points
        .iter()
        .zip(weights)
        .map(|(p, &w)| {
            let mut t =
                crate::algebra::multilinear::tensor_product(&inverse_factors(&p[inner_bits..]));
            for v in &mut t {
                *v *= w;
            }
            t
        })
        .collect();

    let process_tile = |(tile_id, dst): (usize, &mut [F])| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if inner_len >= 4 {
            use core::arch::x86_64::_mm512_xor_si512;

            use crate::algebra::fields::poly128::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
            };
            let prepped: Vec<_> = outer_tables
                .iter()
                .map(|o| unsafe {
                    let b = broadcast_128x4(o[tile_id]);
                    (b, prep_sum_128x4(b))
                })
                .collect();
            let mut i = 0;
            while i < inner_len {
                unsafe {
                    let mut acc = Acc128x4::zero();
                    for (inner, &(b, s)) in inner_tables.iter().zip(&prepped) {
                        acc.mac_prepped(load_128x4(inner.as_ptr().add(i)), b, s);
                    }
                    let cur = load_128x4(dst.as_ptr().add(i));
                    store_128x4(dst.as_mut_ptr().add(i), _mm512_xor_si512(cur, acc.reduce()));
                }
                i += 4;
            }
            return;
        }

        for (inner, outer) in inner_tables.iter().zip(&outer_tables) {
            let scale = outer[tile_id];
            for (d, &v) in dst.iter_mut().zip(inner) {
                *d += scale * v;
            }
        }
    };

    if num_tiles >= 8 {
        h0.par_chunks_exact_mut(inner_len)
            .enumerate()
            .for_each(process_tile);
    } else {
        h0.chunks_exact_mut(inner_len)
            .enumerate()
            .for_each(process_tile);
    }
}

/// Build the `blocks` transposed selector tables `H_1, ..., H_c` of length `1 << log_cols`
/// in parallel, preserving the exact sampled order of `indices` (`tau^0, tau^1, ...`).
///
/// Evaluates the high bits via `GF(4)` `popcnt` powers (0 field muls) and runs the low bits
/// (`<= 2048` elems = 32 KiB L1-resident) with Algorithm 1 `transpose_inverse_transform`
/// (pure XOR inner layers + 1 top `mul_omega` layer).
pub(crate) fn selector_tables(
    log_cols: usize,
    blocks: usize,
    indices: &[usize],
    tau: F,
) -> (Vec<Vec<F>>, F) {
    let width = 1usize << log_cols;
    let chunk_log = log_cols.min(11); // 2048 elems = 32 KiB L1d-resident
    let chunk_size = 1usize << chunk_log;
    let high_bits = log_cols - chunk_log;
    let num_chunks = 1usize << high_bits;
    let high_mask = num_chunks - 1;
    let low_mask = chunk_size - 1;

    type QueryEntry = (usize, u32, usize, [F; 3]);
    let mut entries: Vec<Vec<QueryEntry>> = vec![Vec::new(); blocks];
    let mut power = F::ONE;
    for &index in indices {
        let blk = index / width;
        let local = index - blk * width;
        let q_hi = local >> chunk_log;
        let q_lo = local & low_mask;
        let zero_q = (!q_hi) & high_mask;
        let zero_q_pop = zero_q.count_ones();
        let w1 = power.mul_omega();
        let w2 = w1 + power;
        entries[blk].push((zero_q, zero_q_pop, q_lo, [power, w1, w2]));
        power *= tau;
    }

    let mut tables: Vec<Vec<MaybeUninit<F>>> =
        (0..blocks).map(|_| huge_uninit_vec(width)).collect();

    let mut chunk_slices: Vec<(usize, usize, &mut [MaybeUninit<F>])> =
        Vec::with_capacity(blocks * num_chunks);
    for (b, table) in tables.iter_mut().enumerate() {
        for (c, slice) in table.chunks_exact_mut(chunk_size).enumerate() {
            chunk_slices.push((b, c, slice));
        }
    }

    #[allow(clippy::needless_for_each)]
    // Parallel via `p3-maybe-rayon` when `parallel` is enabled.
    chunk_slices
        .into_par_iter()
        .for_each(|(b, chunk_id, uninit_slice)| {
            let slice = fill_uninit_slice(uninit_slice, F::ZERO);
            let block_queries = &entries[b];
            if block_queries.is_empty() {
                return;
            }
            for &(zero_q, zero_q_pop, q_lo, pows) in block_queries {
                let c_ones = (zero_q & chunk_id).count_ones();
                let exp = ((2 * (zero_q_pop + c_ones)) % 3) as usize;
                slice[q_lo] += pows[exp];
            }
            transpose_inverse_transform(slice);
        });

    let tables: Vec<Vec<F>> = tables
        .into_iter()
        .map(|t| unsafe { assume_init_vec(t) })
        .collect();

    (tables, power)
}

/// Evaluate `H_1(point), ..., H_c(point)` in `O(q * log_cols)` using 4-bit windowed products (eq. 5.4).
pub(crate) fn selector_values(
    point: &[F],
    blocks: usize,
    indices: &[usize],
    tau: F,
) -> (Vec<F>, F) {
    let windows: Vec<_> = point
        .chunks(4)
        .map(|coordinates| {
            let mut table = [F::ONE; 16];
            for (bit, &x) in coordinates.iter().enumerate() {
                let high = 1 << bit;
                let factor = F::OMEGA2 + x;
                table[high] = factor;
                for mask in 1..high {
                    table[mask | high] = table[mask] * factor;
                }
            }
            table
        })
        .collect();
    let width = 1 << point.len();
    let mut values = vec![F::ZERO; blocks];
    let mut power = F::ONE;
    for &index in indices {
        let absent = (width - 1) ^ (index % width);
        let mut factors = windows
            .iter()
            .enumerate()
            .map(|(i, window)| window[(absent >> (4 * i)) & 15]);
        let first = factors.next().unwrap_or(F::ONE);
        values[index / width] += power * factors.fold(first, |acc, factor| acc * factor);
        power *= tau;
    }
    (values, power)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{
        multilinear::{dot, eq_table},
        qa::{forward_transform, inverse_transform},
    };

    fn binary_point(bits: usize, index: usize) -> Vec<F> {
        (0..bits)
            .map(|b| F::from_bool(index & (1 << b) != 0))
            .collect()
    }

    #[test]
    fn tensor_kernels_match_qa_transforms() {
        let point = [F::from_repr(15), F::from_repr(235), F::from_repr(7)];
        let input: Vec<_> = (0..8).map(|i| F::from_repr(i * i + 36)).collect();
        for (kernel, transform) in [
            (
                forward_kernel as fn(&[F], &[F]) -> F,
                forward_transform as fn(&mut [F], usize),
            ),
            (inverse_kernel, inverse_transform),
        ] {
            let mut output = input.clone();
            transform(&mut output, 1);
            let target: F = input
                .iter()
                .enumerate()
                .map(|(i, &v)| kernel(&point, &binary_point(3, i)) * v)
                .sum();
            assert_eq!(dot(&eq_table(&point), &output), target);
        }
    }

    #[test]
    fn top_down_selector_tables_match_direct_kernels_small_and_large() {
        for log_cols in [5usize, 13usize] {
            let width = 1usize << log_cols;
            let blocks = 4;
            let step = if log_cols == 5 { 3 } else { 431 };
            let indices: Vec<_> = (0..blocks * width).step_by(step).collect();
            let point: Vec<_> = (0..log_cols)
                .map(|i| F::from_repr(100 + 117 * i as u128))
                .collect();
            let tau = F::from_repr(96);
            let (tables, final_power) = selector_tables(log_cols, blocks, &indices, tau);
            let (evaluations, expected_power) = selector_values(&point, blocks, &indices, tau);
            assert_eq!(final_power, expected_power);

            if log_cols == 5 {
                let mut direct = vec![vec![F::ZERO; width]; blocks];
                let mut direct_eval = [F::ZERO; 4];
                let mut power = F::ONE;
                for &index in &indices {
                    let block = index / width;
                    let d = binary_point(log_cols, index % width);
                    for (x, value) in direct[block].iter_mut().enumerate() {
                        *value += power * inverse_kernel(&d, &binary_point(log_cols, x));
                    }
                    direct_eval[block] += power * inverse_kernel(&d, &point);
                    power *= tau;
                }
                assert_eq!(tables, direct);
                assert_eq!(evaluations, direct_eval);
            } else {
                let eq = eq_table(&point);
                for b in 0..blocks {
                    assert_eq!(dot(&eq, &tables[b]), evaluations[b]);
                }
            }
        }
    }

    #[test]
    fn add_scaled_inverse_kernels_matches_direct() {
        use rand::{SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(0x9876);
        for log_cols in [3usize, 11] {
            let n = 1usize << log_cols;
            let pts: Vec<Vec<F>> = (0..19)
                .map(|_| (0..log_cols).map(|_| F::random(&mut rng)).collect())
                .collect();
            let pt_refs: Vec<&[F]> = pts.iter().map(Vec::as_slice).collect();
            let weights: Vec<F> = (0..pts.len()).map(|_| F::random(&mut rng)).collect();
            let base: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();

            let mut fast = base.clone();
            add_scaled_inverse_kernels(&mut fast, &pt_refs, &weights);

            let eval_pt: Vec<F> = (0..log_cols).map(|_| F::random(&mut rng)).collect();
            let eq = eq_table(&eval_pt);
            let mut expected = dot(&eq, &base);
            for (p, &w) in pt_refs.iter().zip(&weights) {
                expected += w * inverse_kernel(p, &eval_pt);
            }
            assert_eq!(dot(&eq, &fast), expected);
            if log_cols == 3 {
                for (i, &val) in fast.iter().enumerate() {
                    let b = binary_point(log_cols, i);
                    let direct = base[i]
                        + pt_refs
                            .iter()
                            .zip(&weights)
                            .map(|(p, &w)| w * inverse_kernel(p, &b))
                            .sum::<F>();
                    assert_eq!(val, direct);
                }
            }
        }
    }
}
