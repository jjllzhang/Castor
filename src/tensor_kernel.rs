//! Tensor kernels and L1-resident commutative top-down selector table builder for QA transforms.

use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::ChallengeField as F;
use crate::alloc_util::{assume_init_vec, fill_uninit_slice, huge_uninit_vec};
use crate::field::BinaryField;

/// Multilinear extension of the forward QA transform matrix.
pub fn forward_kernel(output: &[F], input: &[F]) -> F {
    assert_eq!(output.len(), input.len());
    output
        .iter()
        .zip(input)
        .map(|(&x, &y)| F::ONE + (F::OMEGA2 + x) * y)
        .product()
}

/// Multilinear extension of the inverse QA transform matrix.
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

/// Add `∑_p weights[p] * D̃(points[p], ·)` into `h0` (length `1 << log_cols`) in a single
/// L1-tiled parallel pass using AVX-512 deferred reduction.
#[allow(dead_code)]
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

    // Split into L1-resident inner tensor (up to 9 bits = 512 elems = 8 KiB per point) and outer tensor.
    let inner_bits = log_cols.min(9);
    let inner_len = 1usize << inner_bits;
    let num_tiles = n / inner_len;

    let inner_tables: Vec<Vec<F>> = points
        .iter()
        .map(|p| crate::poly::tensor_product(&inverse_factors(&p[..inner_bits])))
        .collect();
    let outer_tables: Vec<Vec<F>> = points
        .iter()
        .zip(weights)
        .map(|(p, &w)| {
            let mut t = crate::poly::tensor_product(&inverse_factors(&p[inner_bits..]));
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
            use crate::field::simd::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
            };
            use core::arch::x86_64::_mm512_xor_si512;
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

/// Build the `blocks` transposed selector tables of length `1 << log_cols` in parallel.
///
/// Exploits the commutativity of the tensor product `T = ⊗_k [ω², 1; ω, 1]` by evaluating the
/// HIGH bits (`chunk_log .. log_cols`) directly via `GF(4)` `popcnt` powers (0 field multiplies!)
/// and running the LOW bits (`0 .. chunk_log`, 32 KiB L1-resident chunks) completely in L1 cache
/// with AVX-512 SoA Radix-8 transpose butterflies across all `blocks * num_chunks` tasks in parallel.
pub(crate) fn selector_tables(
    log_cols: usize,
    blocks: usize,
    indices: &[usize],
    tau: F,
) -> (Vec<Vec<F>>, F) {
    let width = 1usize << log_cols;
    // 2048 elements of `F4Poly128` = 32 KiB (fits entirely in Zen 4 32 KiB L1d cache!).
    let chunk_log = log_cols.min(11);
    let chunk_size = 1usize << chunk_log;
    let high_bits = log_cols - chunk_log;
    let num_chunks = 1usize << high_bits;
    let high_mask = num_chunks - 1;
    let low_mask = chunk_size - 1;

    // Precompute `(zero_q_mask, zero_q_pop, q_lo, [w, ωw, ω²w])` per query grouped by block.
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
        let w2 = w1 + power; // ω² = ω + 1
        entries[blk].push((zero_q, zero_q_pop, q_lo, [power, w1, w2]));
        power *= tau;
    }

    let mut tables: Vec<Vec<MaybeUninit<F>>> =
        (0..blocks).map(|_| huge_uninit_vec(width)).collect();

    // Flatten all `blocks * num_chunks` independent L1-resident chunk tasks into one parallel loop.
    let mut chunk_slices: Vec<(usize, usize, &mut [MaybeUninit<F>])> =
        Vec::with_capacity(blocks * num_chunks);
    for (b, table) in tables.iter_mut().enumerate() {
        for (c, slice) in table.chunks_exact_mut(chunk_size).enumerate() {
            chunk_slices.push((b, c, slice));
        }
    }

    chunk_slices
        .into_par_iter()
        .for_each(|(b, chunk_id, uninit_slice)| {
            let slice = fill_uninit_slice(uninit_slice, F::ZERO);
            let block_queries = &entries[b];
            if block_queries.is_empty() {
                return;
            }
            for &(zero_q, zero_q_pop, q_lo, pows) in block_queries {
                // High-bit tensor entry T_{high}[chunk_id, q_hi] = ω^(c_ones + 2 * c_zeros)
                // where c_ones = popcnt(zero_q & chunk_id), c_zeros = zero_q_pop - c_ones,
                // so c_ones + 2*c_zeros = 2*zero_q_pop - c_ones ≡ 2*(zero_q_pop + c_ones) (mod 3).
                let c_ones = (zero_q & chunk_id).count_ones();
                let exp = ((2 * (zero_q_pop + c_ones)) % 3) as usize;
                slice[q_lo] += pows[exp];
            }
            transpose_chunk_inplace(slice);
        });

    // SAFETY: Every chunk in every table was initialized by `fill_uninit_slice` above.
    let tables: Vec<Vec<F>> = tables
        .into_iter()
        .map(|t| unsafe { assume_init_vec(t) })
        .collect();

    (tables, power)
}

/// In-place transpose QA transform `(x, y) -> (ω²x + y, ωx + y)` on a single L1-resident chunk.
fn transpose_chunk_inplace(values: &mut [F]) {
    let n = values.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if n >= 16 {
        unsafe {
            transpose_chunk_avx512(values);
        }
        return;
    }

    transpose_chunk_scalar(values);
}

fn transpose_chunk_scalar(values: &mut [F]) {
    let n = values.len();
    let log_n = n.ilog2() as usize;
    for layer in 0..log_n {
        let stride = 1usize << layer;
        let step = stride << 1;
        for blk in (0..n).step_by(step) {
            for j in 0..stride {
                let i = blk + j;
                let high = values[i].mul_omega() + values[i + stride];
                values[i] += high;
                values[i + stride] = high;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
unsafe fn transpose_chunk_avx512(values: &mut [F]) {
    use crate::field::simd::avx512_soa::{
        Soa512, aos_to_soa_128, butterfly_transpose_radix4_soa, butterfly_transpose_soa,
        soa_to_aos_128,
    };
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load_raw(ptr: *const u8) -> Soa512 {
        unsafe {
            (
                _mm512_loadu_si512(ptr.cast()),
                _mm512_loadu_si512(ptr.add(64).cast()),
            )
        }
    }

    #[inline(always)]
    unsafe fn store_raw(ptr: *mut u8, s: Soa512) {
        unsafe {
            _mm512_storeu_si512(ptr.cast(), s.0);
            _mm512_storeu_si512(ptr.add(64).cast(), s.1);
        }
    }

    #[inline(always)]
    unsafe fn store_aos(ptr: *mut u8, s: Soa512) {
        unsafe {
            let (v0, v1) = soa_to_aos_128(s);
            _mm512_storeu_si512(ptr.cast(), v0);
            _mm512_storeu_si512(ptr.add(64).cast(), v1);
        }
    }

    #[inline(always)]
    unsafe fn butterfly_transpose_radix8_soa(x: &mut [Soa512; 8]) {
        unsafe {
            let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
            butterfly_transpose_radix4_soa(x0, x1, x2, x3);
            butterfly_transpose_radix4_soa(x4, x5, x6, x7);
            butterfly_transpose_soa(x0, x4);
            butterfly_transpose_soa(x1, x5);
            butterfly_transpose_soa(x2, x6);
            butterfly_transpose_soa(x3, x7);
        }
    }

    let n = values.len();
    let log_n = n.ilog2() as usize;
    let ptr = values.as_mut_ptr().cast::<u8>();

    unsafe {
        // Bottom 3 layers (`stride = 1, 2, 4`) in 16-element blocks, leaving output in `Soa512` layout.
        let idx_even_lo = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        let idx_odd_lo = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        let idx_inter0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
        let idx_inter1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);

        let mut blk = 0;
        while blk < n {
            let p = ptr.add(blk * 16);
            let z0 = _mm512_loadu_si512(p.cast());
            let z1 = _mm512_loadu_si512(p.add(64).cast());
            let z2 = _mm512_loadu_si512(p.add(128).cast());
            let z3 = _mm512_loadu_si512(p.add(192).cast());

            // Layer 0 (stride 1)
            let e0 = _mm512_permutex2var_epi64(z0, idx_even_lo, z1);
            let o0 = _mm512_permutex2var_epi64(z0, idx_odd_lo, z1);
            let e1 = _mm512_permutex2var_epi64(z2, idx_even_lo, z3);
            let o1 = _mm512_permutex2var_epi64(z2, idx_odd_lo, z3);
            let mut se = aos_to_soa_128(e0, e1);
            let mut so = aos_to_soa_128(o0, o1);
            butterfly_transpose_soa(&mut se, &mut so);
            let (ne0, ne1) = soa_to_aos_128(se);
            let (no0, no1) = soa_to_aos_128(so);
            let z0 = _mm512_permutex2var_epi64(ne0, idx_inter0, no0);
            let z1 = _mm512_permutex2var_epi64(ne0, idx_inter1, no0);
            let z2 = _mm512_permutex2var_epi64(ne1, idx_inter0, no1);
            let z3 = _mm512_permutex2var_epi64(ne1, idx_inter1, no1);

            // Layer 1 (stride 2)
            let lo0 = _mm512_shuffle_i64x2::<0x44>(z0, z1);
            let hi0 = _mm512_shuffle_i64x2::<0xee>(z0, z1);
            let lo1 = _mm512_shuffle_i64x2::<0x44>(z2, z3);
            let hi1 = _mm512_shuffle_i64x2::<0xee>(z2, z3);
            let mut slo = aos_to_soa_128(lo0, lo1);
            let mut shi = aos_to_soa_128(hi0, hi1);
            butterfly_transpose_soa(&mut slo, &mut shi);
            let (nlo0, nlo1) = soa_to_aos_128(slo);
            let (nhi0, nhi1) = soa_to_aos_128(shi);
            let z0 = _mm512_shuffle_i64x2::<0x44>(nlo0, nhi0);
            let z1 = _mm512_shuffle_i64x2::<0xee>(nlo0, nhi0);
            let z2 = _mm512_shuffle_i64x2::<0x44>(nlo1, nhi1);
            let z3 = _mm512_shuffle_i64x2::<0xee>(nlo1, nhi1);

            // Layer 2 (stride 4)
            let mut s0 = aos_to_soa_128(z0, z2);
            let mut s1 = aos_to_soa_128(z1, z3);
            butterfly_transpose_soa(&mut s0, &mut s1);
            let (r0, r2) = soa_to_aos_128(s0);
            let (r1, r3) = soa_to_aos_128(s1);
            store_raw(p, aos_to_soa_128(r0, r1));
            store_raw(p.add(128), aos_to_soa_128(r2, r3));

            blk += 16;
        }

        // Remaining `rem_layers = log_n - 3` layers on `m = n / 8` 128-byte `Soa512` blocks!
        let m = n / 8;
        let rem_layers = log_n - 3;
        let mut layer = 0;

        while layer + 3 < rem_layers {
            let stride = 1usize << layer;
            let step = stride << 3;
            let sb = stride * 128;
            let mut b = 0;
            while b < m {
                for j in 0..stride {
                    let p = ptr.add((b + j) * 128);
                    let mut x = [
                        load_raw(p),
                        load_raw(p.add(sb)),
                        load_raw(p.add(2 * sb)),
                        load_raw(p.add(3 * sb)),
                        load_raw(p.add(4 * sb)),
                        load_raw(p.add(5 * sb)),
                        load_raw(p.add(6 * sb)),
                        load_raw(p.add(7 * sb)),
                    ];
                    butterfly_transpose_radix8_soa(&mut x);
                    store_raw(p, x[0]);
                    store_raw(p.add(sb), x[1]);
                    store_raw(p.add(2 * sb), x[2]);
                    store_raw(p.add(3 * sb), x[3]);
                    store_raw(p.add(4 * sb), x[4]);
                    store_raw(p.add(5 * sb), x[5]);
                    store_raw(p.add(6 * sb), x[6]);
                    store_raw(p.add(7 * sb), x[7]);
                }
                b += step;
            }
            layer += 3;
        }

        // Final pass converting back to AoS on the fly.
        let left = rem_layers - layer;
        let stride = 1usize << layer;
        let sb = stride * 128;
        match left {
            3 => {
                for j in 0..stride {
                    let p = ptr.add(j * 128);
                    let mut x = [
                        load_raw(p),
                        load_raw(p.add(sb)),
                        load_raw(p.add(2 * sb)),
                        load_raw(p.add(3 * sb)),
                        load_raw(p.add(4 * sb)),
                        load_raw(p.add(5 * sb)),
                        load_raw(p.add(6 * sb)),
                        load_raw(p.add(7 * sb)),
                    ];
                    butterfly_transpose_radix8_soa(&mut x);
                    store_aos(p, x[0]);
                    store_aos(p.add(sb), x[1]);
                    store_aos(p.add(2 * sb), x[2]);
                    store_aos(p.add(3 * sb), x[3]);
                    store_aos(p.add(4 * sb), x[4]);
                    store_aos(p.add(5 * sb), x[5]);
                    store_aos(p.add(6 * sb), x[6]);
                    store_aos(p.add(7 * sb), x[7]);
                }
            }
            2 => {
                for j in 0..stride {
                    let p = ptr.add(j * 128);
                    let mut x0 = load_raw(p);
                    let mut x1 = load_raw(p.add(sb));
                    let mut x2 = load_raw(p.add(2 * sb));
                    let mut x3 = load_raw(p.add(3 * sb));
                    butterfly_transpose_radix4_soa(&mut x0, &mut x1, &mut x2, &mut x3);
                    store_aos(p, x0);
                    store_aos(p.add(sb), x1);
                    store_aos(p.add(2 * sb), x2);
                    store_aos(p.add(3 * sb), x3);
                }
            }
            1 => {
                for j in 0..stride {
                    let p = ptr.add(j * 128);
                    let mut x0 = load_raw(p);
                    let mut x1 = load_raw(p.add(sb));
                    butterfly_transpose_soa(&mut x0, &mut x1);
                    store_aos(p, x0);
                    store_aos(p.add(sb), x1);
                }
            }
            0 => {
                for j in 0..m {
                    let p = ptr.add(j * 128);
                    store_aos(p, load_raw(p));
                }
            }
            _ => unreachable!(),
        }
    }
}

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
    use crate::poly::{dot, eq_table};
    use crate::qa_encode::{forward_transform, inverse_transform};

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
                forward_transform::<F> as fn(&mut [F], usize),
            ),
            (inverse_kernel, inverse_transform::<F>),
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
        // Small (`log_cols = 5 < chunk_log = 11`)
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
                // Verify multilinear evaluation of `tables[b]` at `point` equals `selector_values[b]`!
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
            let pts: Vec<Vec<F>> = (0..7)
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
