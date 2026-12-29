//! Multilinear tables and AVX-512 deferred-reduction evaluations / row folds over `Poly128`.

use p3_maybe_rayon::prelude::*;

use crate::{
    ChallengeField as F,
    algebra::fields::BinaryField,
    buffer::{assume_init_vec, huge_uninit_vec},
};

/// Compute the multilinear equality table `eq(point, ·)` in increasing index order
/// (first variable in the low bit), accelerated with AVX-512 and Rayon for large tables.
pub(crate) fn eq_table(point: &[F]) -> Vec<F> {
    let total = 1usize << point.len();
    let mut weights_u = huge_uninit_vec::<F>(total);
    weights_u[0].write(F::ONE);
    for (axis, &coordinate) in point.iter().enumerate() {
        let width = 1usize << axis;
        let (low_u, high_u) = weights_u[..2 * width].split_at_mut(width);
        // SAFETY: `low_u[..width]` was fully initialized in previous iterations (`axis = 0` wrote
        // index 0, and each iteration writes `high_u[..width]`).
        let low = unsafe { core::slice::from_raw_parts_mut(low_u.as_mut_ptr().cast::<F>(), width) };
        if width >= 16384 {
            low.par_chunks_mut(4096)
                .zip(high_u.par_chunks_mut(4096))
                .for_each(|(lo, hi)| eq_expand_slice_uninit(lo, hi, coordinate));
        } else {
            eq_expand_slice_uninit(low, high_u, coordinate);
        }
    }
    // SAFETY: All `1 << point.len()` slots have been written.
    unsafe { assume_init_vec(weights_u) }
}

#[inline]
fn eq_expand_slice(low: &mut [F], high: &mut [F], coord: F) {
    // SAFETY: `eq_expand_slice_uninit` writes every element of `high` with an initialized `F`.
    eq_expand_slice_uninit(
        low,
        unsafe { crate::buffer::slice_as_uninit_mut(high) },
        coord,
    );
}

#[inline]
fn eq_expand_slice_uninit(low: &mut [F], high: &mut [core::mem::MaybeUninit<F>], coord: F) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    {
        use core::arch::x86_64::*;

        use crate::algebra::fields::poly128::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        let (lo_c, lo_t) = low.as_chunks_mut::<4>();
        let (hi_c, hi_t) = high.as_chunks_mut::<4>();
        unsafe {
            let right = broadcast_128x4(coord);
            let right_sum = prep_sum_128x4(right);
            for (lo, hi) in lo_c.iter_mut().zip(hi_c) {
                let lv = load_128x4(lo.as_ptr());
                let hv = mul_128x4_prepped(lv, right, right_sum);
                store_128x4(hi.as_mut_ptr().cast::<F>(), hv);
                store_128x4(lo.as_mut_ptr(), _mm512_xor_si512(lv, hv));
            }
        }
        for (lo, hi) in lo_t.iter_mut().zip(hi_t) {
            let hv = *lo * coord;
            hi.write(hv);
            *lo += hv;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    for (lo, hi) in low.iter_mut().zip(high) {
        let hv = *lo * coord;
        hi.write(hv);
        *lo += hv;
    }
}

#[inline]
pub(crate) fn eq_index(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(var, &x)| {
            if (index >> var) & 1 == 0 {
                F::ONE + x
            } else {
                x
            }
        })
        .product()
}

#[inline]
pub(crate) fn eq_points(left: &[F], right: &[F]) -> F {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(&x, &y)| F::ONE + x + y)
        .product()
}

/// Inner product `∑ weights[i] * values[i]` using AVX-512 deferred reduction.
pub(crate) fn dot(weights: &[F], values: &[F]) -> F {
    assert_eq!(weights.len(), values.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    {
        use crate::algebra::fields::poly128::avx512::{Acc128x4, load_128x4};
        let (wc, wt) = weights.as_chunks::<4>();
        let (vc, vt) = values.as_chunks::<4>();
        unsafe {
            let mut acc = Acc128x4::zero();
            for (w, v) in wc.iter().zip(vc) {
                acc.mac(load_128x4(w.as_ptr()), load_128x4(v.as_ptr()));
            }
            let mut sum = acc.reduce_horizontal();
            for (&w, &v) in wt.iter().zip(vt) {
                sum += w * v;
            }
            sum
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    weights.iter().zip(values).map(|(&w, &x)| w * x).sum()
}

/// Fold a column-interleaved matrix `matrix` (`cols` columns of height `height`, `height` even)
/// in half along rows:
/// `out[c * half + i] = matrix[c * height + i] + r * (matrix[c * height + i] + matrix[c * height + half + i])`.
pub(crate) fn fold_rows_half(matrix: &[F], height: usize, r: F) -> Vec<F> {
    assert!(height >= 2 && height.is_multiple_of(2));
    assert_eq!(matrix.len() % height, 0);
    let cols = matrix.len() / height;
    let half = height / 2;
    let out_len = cols * half;
    let mut out_uninit = huge_uninit_vec::<F>(out_len);

    let chunk_cols = cols.min(2048);
    let fold_block = |(dst_u, src): (&mut [core::mem::MaybeUninit<F>], &[F])| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if half >= 4 && half.is_multiple_of(4) {
            use core::arch::x86_64::_mm512_xor_si512;

            use crate::algebra::fields::poly128::avx512::{
                broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
            };
            unsafe {
                let rv = broadcast_128x4(r);
                let rs = prep_sum_128x4(rv);
                for (dcol, scol) in dst_u.chunks_exact_mut(half).zip(src.chunks_exact(height)) {
                    let dp = dcol.as_mut_ptr().cast::<F>();
                    let sp0 = scol.as_ptr();
                    let sp1 = scol.as_ptr().add(half);
                    let mut i = 0;
                    while i < half {
                        let a = load_128x4(sp0.add(i));
                        let b = load_128x4(sp1.add(i));
                        let diff = _mm512_xor_si512(a, b);
                        let res = _mm512_xor_si512(a, mul_128x4_prepped(diff, rv, rs));
                        store_128x4(dp.add(i), res);
                        i += 4;
                    }
                }
            }
            return;
        }
        for (dcol, scol) in dst_u.chunks_exact_mut(half).zip(src.chunks_exact(height)) {
            let (lo, hi) = scol.split_at(half);
            for (d, (&a, &b)) in dcol.iter_mut().zip(lo.iter().zip(hi)) {
                d.write(a + r * (a + b));
            }
        }
    };

    if out_len >= 16384 {
        out_uninit
            .par_chunks_mut(chunk_cols * half)
            .zip(matrix.par_chunks(chunk_cols * height))
            .for_each(fold_block);
    } else {
        fold_block((&mut out_uninit, matrix));
    }

    // SAFETY: Every element of `out_uninit` was initialized by `fold_block`.
    unsafe { assume_init_vec(out_uninit) }
}

/// Fold a zero-padded vertical stack of `B` column-interleaved matrices (each `h × cols`, padded
/// to `H_0 = h * 2^ceil(log B)`) by one row-folding step `r`, producing a single column-interleaved
/// matrix of height `H_0 / 2`.
pub(crate) fn fold_stacked_rows_half(tables: &[&[F]], h: usize, r: F) -> Vec<F> {
    let b_count = tables.len();
    assert!(b_count >= 1);
    if b_count == 1 {
        return fold_rows_half(tables[0], h, r);
    }
    let padded_blocks = b_count.next_power_of_two();
    let half_blocks = padded_blocks / 2;
    let half_h = half_blocks * h;
    let cols = tables[0].len() / h;
    for t in tables {
        assert_eq!(t.len(), cols * h);
    }
    let out_len = cols * half_h;
    let mut out_uninit = huge_uninit_vec::<F>(out_len);
    let one_plus_r = F::ONE + r;

    let chunk_cols = cols.min(1024);
    let fold_chunk = |(cid, dst_chunk): (usize, &mut [core::mem::MaybeUninit<F>])| {
        let col_start = cid * chunk_cols;
        let col_count = dst_chunk.len() / half_h;
        for local_c in 0..col_count {
            let col = col_start + local_c;
            let col_dst = &mut dst_chunk[local_c * half_h..(local_c + 1) * half_h];
            for blk in 0..half_blocks {
                let d_slice = &mut col_dst[blk * h..(blk + 1) * h];
                let lo_src = tables.get(blk).map(|t| &t[col * h..(col + 1) * h]);
                let hi_src = tables
                    .get(half_blocks + blk)
                    .map(|t| &t[col * h..(col + 1) * h]);
                match (lo_src, hi_src) {
                    (Some(lo), Some(hi)) => {
                        for (d, (&a, &b)) in d_slice.iter_mut().zip(lo.iter().zip(hi)) {
                            d.write(a + r * (a + b));
                        }
                    }
                    (Some(lo), None) => {
                        for (d, &a) in d_slice.iter_mut().zip(lo) {
                            d.write(one_plus_r * a);
                        }
                    }
                    (None, Some(hi)) => {
                        for (d, &b) in d_slice.iter_mut().zip(hi) {
                            d.write(r * b);
                        }
                    }
                    (None, None) => {
                        for d in d_slice.iter_mut() {
                            d.write(F::ZERO);
                        }
                    }
                }
            }
        }
    };

    if out_len >= 16384 {
        out_uninit
            .par_chunks_mut(chunk_cols * half_h)
            .enumerate()
            .for_each(fold_chunk);
    } else {
        out_uninit
            .chunks_mut(chunk_cols * half_h)
            .enumerate()
            .for_each(fold_chunk);
    }

    // SAFETY: Every slot in `out_uninit` was written above.
    unsafe { assume_init_vec(out_uninit) }
}

/// Compute the rank-1 tensor product `⊗_k [lo_k, hi_k]` in increasing index order
/// (first factor in the low bit).
pub(crate) fn tensor_product(factors: &[[F; 2]]) -> Vec<F> {
    let mut table = Vec::with_capacity(1 << factors.len());
    table.push(F::ONE);
    for &[lo, hi] in factors {
        let width = table.len();
        table.resize(width * 2, F::ZERO);
        let (lower, upper) = table.split_at_mut(width);
        for (x, y) in lower.iter_mut().zip(upper) {
            *y = *x * hi;
            *x *= lo;
        }
    }
    table
}

#[inline]
fn tensor_expand_general_slice(low: &mut [F], high: &mut [F], lo_val: F, hi_val: F) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        use crate::algebra::fields::poly128::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        let (lo_c, lo_t) = low.as_chunks_mut::<4>();
        let (hi_c, hi_t) = high.as_chunks_mut::<4>();
        unsafe {
            let lv_b = broadcast_128x4(lo_val);
            let lv_s = prep_sum_128x4(lv_b);
            let hv_b = broadcast_128x4(hi_val);
            let hv_s = prep_sum_128x4(hv_b);
            for (lo, hi) in lo_c.iter_mut().zip(hi_c) {
                let x = load_128x4(lo.as_ptr());
                store_128x4(hi.as_mut_ptr(), mul_128x4_prepped(x, hv_b, hv_s));
                store_128x4(lo.as_mut_ptr(), mul_128x4_prepped(x, lv_b, lv_s));
            }
        }
        for (lo, hi) in lo_t.iter_mut().zip(hi_t) {
            *hi = *lo * hi_val;
            *lo *= lo_val;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    for (lo, hi) in low.iter_mut().zip(high) {
        *hi = *lo * hi_val;
        *lo *= lo_val;
    }
}

#[inline]
fn xor_add_slice_inplace(dst: &mut [F], src: &[F]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    {
        use core::arch::x86_64::_mm512_xor_si512;

        use crate::algebra::fields::poly128::avx512::{load_128x4, store_128x4};
        let (dc, dt) = dst.as_chunks_mut::<4>();
        let (sc, st) = src.as_chunks::<4>();
        unsafe {
            for (d, s) in dc.iter_mut().zip(sc) {
                let dv = load_128x4(d.as_ptr());
                let sv = load_128x4(s.as_ptr());
                store_128x4(d.as_mut_ptr(), _mm512_xor_si512(dv, sv));
            }
        }
        for (d, &s) in dt.iter_mut().zip(st) {
            *d += s;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    )))]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// Accumulate `coeff * (⊗_k [lo_k, hi_k])` into `dst` (length `1 << factors.len()`) using
/// a reusable `scratch` buffer of the same length, accelerated with AVX-512 (`VPCLMULQDQ`).
pub(crate) fn tensor_product_scaled_add_into(
    dst: &mut [F],
    scratch: &mut [F],
    coeff: F,
    factors: &[[F; 2]],
) {
    let total = 1usize << factors.len();
    debug_assert_eq!(dst.len(), total);
    debug_assert_eq!(scratch.len(), total);
    if coeff == F::ZERO {
        return;
    }
    scratch[0] = coeff;
    for (axis, &[lo, hi]) in factors.iter().enumerate() {
        let width = 1usize << axis;
        let (low, high) = scratch[..2 * width].split_at_mut(width);
        if lo + hi == F::ONE {
            eq_expand_slice(low, high, hi);
        } else {
            tensor_expand_general_slice(low, high, lo, hi);
        }
    }
    xor_add_slice_inplace(dst, scratch);
}

/// Evaluate all `height` rows of a column-interleaved `Poly128` matrix at `points` in a
/// **single parallel pass** using 2D split-eq and AVX-512 deferred reduction.
///
/// Output layout is tag-major: `out[p * height + row] = row_eval(points[p])`.
pub(crate) fn evaluate_rows_at_points(matrix: &[F], height: usize, points: &[&[F]]) -> Vec<F> {
    let num_pts = points.len();
    if num_pts == 0 {
        return Vec::new();
    }
    let log_cols = points[0].len();
    let cols = 1usize << log_cols;
    assert_eq!(matrix.len(), height * cols);
    for p in points {
        assert_eq!(p.len(), log_cols);
    }
    if height == 1 {
        return eval_mle_points(matrix, points);
    }

    // Keep each tile <= 64 KiB so multi-point sweeps stay hot in L1/L2 cache!
    let max_tile_cols = (64 * 1024 / (height * F::NUM_BYTES)).max(16);
    let lo_bits = log_cols.min(max_tile_cols.ilog2() as usize);
    let lo_len = 1usize << lo_bits;
    let eq_los: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..lo_bits])).collect();
    let eq_his: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[lo_bits..])).collect();

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if height.is_multiple_of(4) && lo_len >= 4 {
        use core::arch::x86_64::*;

        use crate::algebra::fields::poly128::avx512::{
            Acc128x4, broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };

        let h_vecs = height / 4;
        let eq_lo_prepped: Vec<Vec<(__m512i, __m512i)>> = eq_los
            .iter()
            .map(|elo| {
                elo.iter()
                    .map(|&w| unsafe {
                        let wb = broadcast_128x4(w);
                        (wb, prep_sum_128x4(wb))
                    })
                    .collect()
            })
            .collect();
        let tile_elems = lo_len * height;

        let accum = |mut totals: Vec<F>, (tile_id, tile): (usize, &[F])| -> Vec<F> {
            let mut accs = vec![unsafe { Acc128x4::zero() }; h_vecs];
            for (p_idx, prepped) in eq_lo_prepped.iter().enumerate() {
                for acc in &mut accs {
                    *acc = unsafe { Acc128x4::zero() };
                }
                for (col, &(wb, ws)) in tile.chunks_exact(height).zip(prepped) {
                    unsafe {
                        for (r, acc) in accs.iter_mut().enumerate() {
                            acc.mac_prepped(load_128x4(col.as_ptr().add(r * 4)), wb, ws);
                        }
                    }
                }
                let hi_w = eq_his[p_idx][tile_id];
                let dst_off = p_idx * height;
                unsafe {
                    let hb = broadcast_128x4(hi_w);
                    let hs = prep_sum_128x4(hb);
                    for (r, acc) in accs.iter().enumerate() {
                        let red = acc.reduce();
                        let scaled = mul_128x4_prepped(red, hb, hs);
                        let prev = load_128x4(totals.as_ptr().add(dst_off + r * 4));
                        store_128x4(
                            totals.as_mut_ptr().add(dst_off + r * 4),
                            _mm512_xor_si512(prev, scaled),
                        );
                    }
                }
            }
            totals
        };

        if matrix.len() >= 16384 && (cols / lo_len) >= 2 {
            return matrix
                .par_chunks_exact(tile_elems)
                .enumerate()
                .par_fold_reduce(
                    || F::zero_vec(num_pts * height),
                    accum,
                    |mut left, right| {
                        for (a, b) in left.iter_mut().zip(right) {
                            *a += b;
                        }
                        left
                    },
                );
        }
        return matrix
            .chunks_exact(tile_elems)
            .enumerate()
            .fold(F::zero_vec(num_pts * height), accum);
    }

    // Portable (and `height == 2`) single-pass 2D split-eq fallback.
    let tile_elems = lo_len * height;
    let accum = |mut totals: Vec<F>, (tile_id, tile): (usize, &[F])| -> Vec<F> {
        let mut local = F::zero_vec(height);
        for (p_idx, elo) in eq_los.iter().enumerate() {
            local.fill(F::ZERO);
            for (col, &lo_w) in tile.chunks_exact(height).zip(elo) {
                for (sum, &val) in local.iter_mut().zip(col) {
                    *sum += lo_w * val;
                }
            }
            let hi_w = eq_his[p_idx][tile_id];
            let dst = &mut totals[p_idx * height..(p_idx + 1) * height];
            for (t, &l) in dst.iter_mut().zip(&local) {
                *t += hi_w * l;
            }
        }
        totals
    };

    if matrix.len() >= 16384 && (cols / lo_len) >= 2 {
        matrix
            .par_chunks_exact(tile_elems)
            .enumerate()
            .par_fold_reduce(
                || F::zero_vec(num_pts * height),
                accum,
                |mut left, right| {
                    for (a, b) in left.iter_mut().zip(right) {
                        *a += b;
                    }
                    left
                },
            )
    } else {
        matrix
            .chunks_exact(tile_elems)
            .enumerate()
            .fold(F::zero_vec(num_pts * height), accum)
    }
}

/// Evaluate a flat multilinear table `table` (`1 << vars`) at `points` in a single parallel 2D split-eq pass.
pub(crate) fn eval_mle_points(table: &[F], points: &[&[F]]) -> Vec<F> {
    let num_pts = points.len();
    if num_pts == 0 {
        return Vec::new();
    }
    let n = table.len();
    assert!(n.is_power_of_two());
    let vars = n.ilog2() as usize;
    for p in points {
        assert_eq!(p.len(), vars);
    }
    if vars == 0 {
        return vec![table[0]; num_pts];
    }
    if n <= 1024 {
        return points.iter().map(|p| dot(&eq_table(p), table)).collect();
    }

    let lo_bits = (vars / 2).clamp(4, 10);
    let lo_len = 1usize << lo_bits;
    let eq_los: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..lo_bits])).collect();
    let eq_his: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[lo_bits..])).collect();

    if n >= 32768 {
        table.par_chunks_exact(lo_len).enumerate().par_fold_reduce(
            || F::zero_vec(num_pts),
            |mut acc, (tile_id, slice)| {
                for (p_idx, (elo, ehi)) in eq_los.iter().zip(&eq_his).enumerate() {
                    acc[p_idx] += ehi[tile_id] * dot(elo, slice);
                }
                acc
            },
            |mut left, right| {
                for (a, b) in left.iter_mut().zip(right) {
                    *a += b;
                }
                left
            },
        )
    } else {
        let mut acc = F::zero_vec(num_pts);
        for (tile_id, slice) in table.chunks_exact(lo_len).enumerate() {
            for (p_idx, (elo, ehi)) in eq_los.iter().zip(&eq_his).enumerate() {
                acc[p_idx] += ehi[tile_id] * dot(elo, slice);
            }
        }
        acc
    }
}

/// Compute both the quadratic sumcheck message `[g(0) = <m0, u0>, c2 = <m0 + m1, u0 + u1>]`
/// and half-table evaluations `[(m0(z_j), m1(z_j))]` in a single parallel pass.
pub(crate) fn eval_halves_and_quad_step(
    m0: &[F],
    m1: &[F],
    u0: &[F],
    u1: &[F],
    points: &[&[F]],
) -> ([F; 2], Vec<[F; 2]>) {
    let n = m0.len();
    assert_eq!(m1.len(), n);
    assert_eq!(u0.len(), n);
    assert_eq!(u1.len(), n);
    assert!(n.is_power_of_two());
    let vars = n.ilog2() as usize;
    let num_pts = points.len();
    for p in points {
        assert_eq!(p.len(), vars);
    }

    if n < 256 {
        let mut g0 = F::ZERO;
        let mut c2 = F::ZERO;
        for i in 0..n {
            g0 += m0[i] * u0[i];
            c2 += (m0[i] + m1[i]) * (u0[i] + u1[i]);
        }
        let tags = points
            .iter()
            .map(|p| {
                let eq = eq_table(p);
                [dot(&eq, m0), dot(&eq, m1)]
            })
            .collect();
        return ([g0, c2], tags);
    }

    let lo_bits = (vars / 2).clamp(4, 10);
    let lo_len = 1usize << lo_bits;
    let eq_los: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..lo_bits])).collect();
    let eq_his: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[lo_bits..])).collect();
    let num_tiles = n / lo_len;

    let accum_tile = |mut acc: ([F; 2], Vec<[F; 2]>), tile_id: usize| -> ([F; 2], Vec<[F; 2]>) {
        let off = tile_id * lo_len;
        let m0_s = &m0[off..off + lo_len];
        let m1_s = &m1[off..off + lo_len];
        let u0_s = &u0[off..off + lo_len];
        let u1_s = &u1[off..off + lo_len];

        let [g0, c2] = {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "vpclmulqdq"
            ))]
            {
                use core::arch::x86_64::_mm512_xor_si512;

                use crate::algebra::fields::poly128::avx512::{Acc128x4, load_128x4};
                unsafe {
                    let mut acc0 = Acc128x4::zero();
                    let mut acc2 = Acc128x4::zero();
                    let mut i = 0;
                    while i < lo_len {
                        let a0 = load_128x4(m0_s.as_ptr().add(i));
                        let a1 = load_128x4(m1_s.as_ptr().add(i));
                        let b0 = load_128x4(u0_s.as_ptr().add(i));
                        let b1 = load_128x4(u1_s.as_ptr().add(i));
                        acc0.mac(a0, b0);
                        acc2.mac(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1));
                        i += 4;
                    }
                    [acc0.reduce_horizontal(), acc2.reduce_horizontal()]
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "vpclmulqdq"
            )))]
            {
                let mut s0 = F::ZERO;
                let mut s2 = F::ZERO;
                for i in 0..lo_len {
                    s0 += m0_s[i] * u0_s[i];
                    s2 += (m0_s[i] + m1_s[i]) * (u0_s[i] + u1_s[i]);
                }
                [s0, s2]
            }
        };

        acc.0[0] += g0;
        acc.0[1] += c2;
        for (p_idx, (elo, ehi)) in eq_los.iter().zip(&eq_his).enumerate() {
            let hi_w = ehi[tile_id];
            acc.1[p_idx][0] += hi_w * dot(elo, m0_s);
            acc.1[p_idx][1] += hi_w * dot(elo, m1_s);
        }
        acc
    };

    let merge = |mut a: ([F; 2], Vec<[F; 2]>), b: ([F; 2], Vec<[F; 2]>)| {
        a.0[0] += b.0[0];
        a.0[1] += b.0[1];
        for (x, y) in a.1.iter_mut().zip(b.1) {
            x[0] += y[0];
            x[1] += y[1];
        }
        a
    };

    if n >= 32768 {
        (0..num_tiles).into_par_iter().par_fold_reduce(
            || ([F::ZERO; 2], vec![[F::ZERO; 2]; num_pts]),
            accum_tile,
            merge,
        )
    } else {
        (0..num_tiles).fold(([F::ZERO; 2], vec![[F::ZERO; 2]; num_pts]), accum_tile)
    }
}

/// In-place high-bit binary fold: `values[i] = values[i] + alpha * (values[i] + values[half + i])`,
/// then truncates `values` to `half`.
pub(crate) fn fold_high_bit_inplace(values: &mut Vec<F>, alpha: F) {
    let total = values.len();
    assert!(total >= 2 && total.is_multiple_of(2));
    let half = total / 2;
    let (lo, hi) = values.split_at_mut(half);

    let fold_chunk = |(l, h): (&mut [F], &[F])| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if l.len() >= 4 {
            use core::arch::x86_64::_mm512_xor_si512;

            use crate::algebra::fields::poly128::avx512::{
                broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
            };
            let (lc, lt) = l.as_chunks_mut::<4>();
            let (hc, ht) = h.as_chunks::<4>();
            unsafe {
                let a = broadcast_128x4(alpha);
                let a_sum = prep_sum_128x4(a);
                for (lv, hv) in lc.iter_mut().zip(hc) {
                    let lo_v = load_128x4(lv.as_ptr());
                    let hi_v = load_128x4(hv.as_ptr());
                    let diff = _mm512_xor_si512(lo_v, hi_v);
                    let out = _mm512_xor_si512(lo_v, mul_128x4_prepped(diff, a, a_sum));
                    store_128x4(lv.as_mut_ptr(), out);
                }
            }
            for (lv, &hv) in lt.iter_mut().zip(ht) {
                *lv = *lv + alpha * (*lv + hv);
            }
            return;
        }
        for (lv, &hv) in l.iter_mut().zip(h) {
            *lv = *lv + alpha * (*lv + hv);
        }
    };

    if half >= 32768 {
        lo.par_chunks_mut(4096)
            .zip(hi.par_chunks(4096))
            .for_each(fold_chunk);
    } else {
        fold_chunk((lo, hi));
    }
    values.truncate(half);
}

/// Update `dst[i] = scale_prev * dst[i] + ∑_j weights[j] * eq(points[j], i)` in an
/// L1-tiled parallel pass using AVX-512 deferred reduction.
pub(crate) fn scale_and_add_eq_tables(
    dst: &mut [F],
    scale_prev: F,
    points: &[&[F]],
    weights: &[F],
) {
    assert_eq!(points.len(), weights.len());
    let n = dst.len();
    assert!(n.is_power_of_two());
    let vars = n.ilog2() as usize;
    for p in points {
        assert_eq!(p.len(), vars);
    }

    if points.is_empty() {
        if scale_prev != F::ONE {
            F::scale_slice_inplace(dst, scale_prev);
        }
        return;
    }
    if vars == 0 {
        let mut v = scale_prev * dst[0];
        for &w in weights {
            v += w;
        }
        dst[0] = v;
        return;
    }

    let inner_bits = vars.min(9);
    let inner_len = 1usize << inner_bits;
    let inner_tables: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..inner_bits])).collect();
    let outer_tables: Vec<Vec<F>> = points
        .iter()
        .zip(weights)
        .map(|(p, &w)| {
            let mut t = eq_table(&p[inner_bits..]);
            for v in &mut t {
                *v *= w;
            }
            t
        })
        .collect();

    let process_tile = |(tile_id, slice): (usize, &mut [F])| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if inner_len >= 4 {
            use crate::algebra::fields::poly128::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
            };
            unsafe {
                let sp = broadcast_128x4(scale_prev);
                let sp_sum = prep_sum_128x4(sp);
                let mut prepped_stack = [(sp, sp_sum); 8];
                let prepped_heap: Vec<_>;
                let prepped: &[_] = if outer_tables.len() <= prepped_stack.len() {
                    for (slot, o) in prepped_stack.iter_mut().zip(&outer_tables) {
                        let b = broadcast_128x4(o[tile_id]);
                        *slot = (b, prep_sum_128x4(b));
                    }
                    &prepped_stack[..outer_tables.len()]
                } else {
                    prepped_heap = outer_tables
                        .iter()
                        .map(|o| {
                            let b = broadcast_128x4(o[tile_id]);
                            (b, prep_sum_128x4(b))
                        })
                        .collect();
                    &prepped_heap
                };
                let mut i = 0;
                while i < inner_len {
                    let mut acc = Acc128x4::zero();
                    if scale_prev != F::ZERO {
                        acc.mac_prepped(load_128x4(slice.as_ptr().add(i)), sp, sp_sum);
                    }
                    for (inner, &(b, s)) in inner_tables.iter().zip(prepped) {
                        acc.mac_prepped(load_128x4(inner.as_ptr().add(i)), b, s);
                    }
                    store_128x4(slice.as_mut_ptr().add(i), acc.reduce());
                    i += 4;
                }
            }
            return;
        }

        for d in slice.iter_mut() {
            *d *= scale_prev;
        }
        for (inner, outer) in inner_tables.iter().zip(&outer_tables) {
            let scale = outer[tile_id];
            for (d, &v) in slice.iter_mut().zip(inner) {
                *d += scale * v;
            }
        }
    };

    if n >= 32768 {
        dst.par_chunks_exact_mut(inner_len)
            .enumerate()
            .for_each(process_tile);
    } else {
        dst.chunks_exact_mut(inner_len)
            .enumerate()
            .for_each(process_tile);
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn equality_tables_match_scalar_products() {
        let point = [F::from_repr(2), F::from_repr(9), F::from_repr(11)];
        let weights = eq_table(&point);
        assert_eq!(weights.len(), 8);
        for (index, weight) in weights.into_iter().enumerate() {
            assert_eq!(weight, eq_index(&point, index));
            let boolean: Vec<_> = (0..3)
                .map(|i| F::from_bool((index >> i) & 1 == 1))
                .collect();
            assert_eq!(weight, eq_points(&point, &boolean));
        }
    }

    #[test]
    fn row_evals_and_row_folds_match_naive() {
        let mut rng = StdRng::seed_from_u64(4242);
        let height = 32;
        let log_cols = 11;
        let cols = 1usize << log_cols;
        let witness: Vec<F> = (0..height * cols).map(|_| F::random(&mut rng)).collect();

        let pts: Vec<Vec<F>> = (0..5)
            .map(|_| (0..log_cols).map(|_| F::random(&mut rng)).collect())
            .collect();
        let pt_refs: Vec<&[F]> = pts.iter().map(Vec::as_slice).collect();
        let batched = evaluate_rows_at_points(&witness, height, &pt_refs);

        for (idx, pt) in pts.iter().enumerate() {
            let col_w = eq_table(pt);
            let mut expected = vec![F::ZERO; height];
            for (col, &cw) in witness.chunks_exact(height).zip(&col_w) {
                for (dst, &x) in expected.iter_mut().zip(col) {
                    *dst += cw * x;
                }
            }
            assert_eq!(
                &batched[idx * height..(idx + 1) * height],
                expected.as_slice()
            );
        }

        let r = F::random(&mut rng);
        let folded = fold_rows_half(&witness, height, r);
        assert_eq!(folded.len(), (height / 2) * cols);
        let folded_evals = evaluate_rows_at_points(&folded, height / 2, &[pt_refs[0]]);
        for i in 0..height / 2 {
            let exp = batched[i] + r * (batched[i] + batched[height / 2 + i]);
            assert_eq!(folded_evals[i], exp);
        }
    }

    #[test]
    fn beep_fold_and_eq_update_kernels_match_naive() {
        let mut rng = StdRng::seed_from_u64(0xBEEF_1234);
        for vars in [3usize, 11] {
            let n = 1usize << vars;
            let m0: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let m1: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let u0: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let u1: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let pts: Vec<Vec<F>> = (0..4)
                .map(|_| (0..vars).map(|_| F::random(&mut rng)).collect())
                .collect();
            let pt_refs: Vec<&[F]> = pts.iter().map(Vec::as_slice).collect();

            let ([g0, c2], tags) = eval_halves_and_quad_step(&m0, &m1, &u0, &u1, &pt_refs);
            let exp_g0: F = m0.iter().zip(&u0).map(|(&a, &b)| a * b).sum();
            let exp_c2: F = (0..n).map(|i| (m0[i] + m1[i]) * (u0[i] + u1[i])).sum();
            assert_eq!((g0, c2), (exp_g0, exp_c2));

            let m0_evals = eval_mle_points(&m0, &pt_refs);
            for (idx, pt) in pt_refs.iter().enumerate() {
                let eq = eq_table(pt);
                let e0 = dot(&eq, &m0);
                let e1 = dot(&eq, &m1);
                assert_eq!(tags[idx], [e0, e1]);
                assert_eq!(m0_evals[idx], e0);
            }

            let alpha = F::random(&mut rng);
            let mut folded_m = [m0.as_slice(), m1.as_slice()].concat();
            let mut folded_u = [u0.as_slice(), u1.as_slice()].concat();
            fold_high_bit_inplace(&mut folded_m, alpha);
            fold_high_bit_inplace(&mut folded_u, alpha);
            let mu = exp_g0 + dot(&m1, &u1);
            let g_alpha = g0 + alpha * (mu + c2 + alpha * c2);
            assert_eq!(dot(&folded_m, &folded_u), g_alpha);

            let scale_prev = F::random(&mut rng);
            let weights: Vec<F> = (0..pts.len()).map(|_| F::random(&mut rng)).collect();
            let mut updated_u = folded_u.clone();
            scale_and_add_eq_tables(&mut updated_u, scale_prev, &pt_refs, &weights);
            let mut exp_mu = scale_prev * g_alpha;
            for (idx, &w) in weights.iter().enumerate() {
                exp_mu += w * (tags[idx][0] + alpha * (tags[idx][0] + tags[idx][1]));
            }
            assert_eq!(dot(&folded_m, &updated_u), exp_mu);
        }
    }

    #[test]
    fn tensor_product_scaled_add_matches_naive() {
        let mut rng = StdRng::seed_from_u64(0x7E57_F001);
        for vars in [0usize, 1, 2, 3, 4, 8] {
            let n = 1usize << vars;
            let mut got = F::zero_vec(n);
            let mut expected = F::zero_vec(n);
            let mut scratch = F::zero_vec(n);

            for term_idx in 0..12 {
                let coeff = if term_idx == 5 {
                    F::ZERO
                } else {
                    F::random(&mut rng)
                };
                let factors: Vec<[F; 2]> = (0..vars)
                    .map(|j| {
                        if (term_idx + j) % 2 == 0 {
                            let x = F::random(&mut rng);
                            [F::ONE + x, x]
                        } else {
                            [F::random(&mut rng), F::random(&mut rng)]
                        }
                    })
                    .collect();

                tensor_product_scaled_add_into(&mut got, &mut scratch, coeff, &factors);
                let t = tensor_product(&factors);
                for (dst, &val) in expected.iter_mut().zip(&t) {
                    *dst += coeff * val;
                }
            }
            assert_eq!(got, expected, "mismatch at vars={vars}");
        }
    }
}
