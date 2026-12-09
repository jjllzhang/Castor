# Castor Benchmark Results

Measurements of [Castor](https://github.com/jjllzhang/castor) (base commit `2158d58` + protocol-preserving systems fixes) for `k` (number of multilinear variables, `--m` in the CLI) from `20` to `30` across `F4Poly32`, `F4Poly64`, and `F4Poly128` witnesses at outer QA code rates `1/2` and `1/4`, together with thread-scaling measurements and per-phase / proof-size breakdowns. Relative to upstream, `src/bin/bench_pcs.rs` lifts the CLI upper guard from `m <= 28` to `m <= 30`, and four protocol-preserving engineering fixes eliminate multi-thread contention without altering commitments, transcripts, or proof bytes: (1) disjoint 2 MiB-aligned parallel page prefaulting on `work`/`parity` plus raising `HUGEPAGE_THRESHOLD` to `32 MiB` to avoid THP PMD lock contention on short-lived `2–16 MiB` buffers, (2) single-pass L1-fused Radix-16 super-column blocking for `> 2 MiB` tiles (`k = 30`), (3) parallel `materialize_initial_u`, initial RS-BEEP message copy, and sparse-active `transpose_encode_sparse_add_into`, and (4) small-size parallelization thresholds, row-parallel medium RS encoding, stack-allocated tile buffers, and in-place BEEP high-bit folding.

## Setup & Parameters

- **Hardware & Runtime**: AMD EPYC 9754 (128 cores / 256 threads, 1 socket, NPS4: 4 NUMA nodes × 32 cores × 3 DDR5 channels, 16 MiB L3 per 8-core CCX, 64 MiB L3 per NUMA node), 503 GiB RAM, Linux `schedutil` governor. Consistent with `pcs-bench`, 32-thread runs pin NUMA node 0 (`taskset -c 0-31`, `--threads 32`); thread-scaling runs pin CPU `0` (`--threads 1`) and CPUs `0–7` (`--threads 8`, 1 CCX). Optimized release build (`rustc 1.95.0 (59807616e 2026-04-14)`, `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `target-cpu=native`, `parallel` feature enabled).
- **Field & Challenges**: Native split bit-plane binary extension fields `F4Poly32` ($\mathbb{F}_{2^{32}}$), `F4Poly64` ($\mathbb{F}_{2^{64}}$), and `F4Poly128` ($\mathbb{F}_{2^{128}}$) for witness evaluation tables (systematic columns); `F4Poly128` ($\mathbb{F}_{2^{128}}$) for outer parity columns, QA multipliers, opening-point coordinates, claimed evaluations, and challenges.
- **Hash / Transcript**: Keyed BLAKE3 Merkle trees (16-way AVX-512) with natural-order leaves and shared Merkle multiproofs; keyed BLAKE3 Fiat–Shamir transcript.
- **Security Target**: 100-bit pure round-by-round (RBR) soundness budget (`--rbr-bits 100`, `--radius-mode endpoint`, automatic maximum certified outer QA relative distance $\delta$, no PoW grinding). Across all measured `(rate, k)` configurations, `setup_bits >= 100.00` and `rbr_bits` ranges from `100.02` to `100.68` bits (conservative `rbr_cons_bits`: `100.02` to `100.67`). These numerical bounds pertain to the interactive model under the independent uniform QA multiplier assumption; Fiat–Shamir knowledge soundness requires a separate analysis.
- **Scheme Constants**: Outer matrix rows `r = 5` (`32` rows, $K = 2^{k-5}$ columns); outer inverse QA code rate `c` in `{2, 4}` (rates `1/2`, `1/4`); default multi-stage rate-`1/8` interleaved additive RS-BEEP inner opening (`rs_log_blowup = 3`, `rs_log_interleave = 3`, `rs_max_final_log = 7`, `rs_prelock = 2`, `rs_step_tags = 5`, auto `rs_queries = 67`, `main_cap_log = 0`, `rs_cap_log = 0`).
- **Reproducibility / Point Sampling**: Fixed `--seed 20261119` (`StdRng`), reusing the generated witness, setup (`seed ^ 1`), and opening point across warmup and measured samples within each configuration.

## Measurement Methodology

- **Sampling**: Each configuration runs in an isolated OS process with warmup iterations (`8` for multi-thread `k <= 24`, `2` for `k = 24 (1T)` and `k = 26`, `1` for `k >= 28` so `schedutil` reaches steady boost frequency on short runs) followed by 3 measured samples; reported timings are **arithmetic means** across the 3 measured samples (medians are also recorded in [`castor.csv`](castor.csv)).
- **Timing Scope**:
  - `Setup` (`CastorPcs::setup`): samples outer QA spectra and builds the static RS-BEEP parameter Merkle tree (`cm_A`); reported separately ahead of `Commit`.
  - `Commit`: includes outer QA encoding, natural-order Merkle tree construction (`encode_merkle`), and commit-phase $B_0$ row evaluation tags (`outer_tags`); excludes witness generation and `witness.clone()`.
  - `Open`: reuses `CommitmentData` and **includes computing the claimed evaluation value** (`row_eval`), row folding, dynamic RS-BEEP spectrum commitment, inner pre-locks, main column opening, dual selector construction, cubic sumcheck, and inner RS-BEEP opening; excludes proof serialization (`to_bytes()`).
  - `Prover`: arithmetic mean of each sample's `Commit + Open` sum computed at full precision prior to rounding.
  - `Verify`: verifies the opening proof against `CastorCommitment`, evaluation point, and claimed evaluation value.
  - `Peak RSS`: whole-process peak resident set size (`os.wait4` `ru_maxrss`, converted to GiB via `1 GiB = 1024^2 KiB`) for each isolated process, including setup, witness retention/cloning across iterations, warmup, and verification.
- **Proof Size**: Reported in KiB (`1 KiB = 1024 bytes`) rounded to 3 decimal places; **includes** the commitment (`CastorProof::to_bytes().len() + CastorCommitment::to_bytes().len()`, i.e., opening + 32 B root + `B_0` row tags). Because `CastorCommitment` (`16.0–17.5 KiB` at `r = 5`) can be reused across multiple openings, `commitment_bytes` and `opening_bytes` are also recorded separately in [`castor.csv`](castor.csv) and the proof-size breakdown below.
- **Verification**: Every warmup and measured sample across all 44 configurations passed verification (`status = OK`).

## Results

`k` denotes the number of multilinear variables (`2^k` witness field elements). All core configurations below use `r = 5` (`32` rows), 32 pinned physical cores (`CPUs 0–31`), and `100`-bit pure RBR target.

### GF(2^32) witness (`F4Poly32`), GF(2^128) challenges — Rate 1/2

| k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.004 | 0.018 | 0.009 | 0.027 | 0.795 | 221.703 | 0.055 |
| 22 | 0.009 | 0.024 | 0.019 | 0.044 | 0.583 | 276.266 | 0.297 |
| 24 | 0.042 | 0.058 | 0.048 | 0.107 | 0.811 | 305.328 | 0.969 |
| 26 | 0.142 | 0.218 | 0.205 | 0.422 | 1.137 | 368.203 | 2.918 |
| 28 | 0.640 | 0.872 | 0.905 | 1.776 | 1.036 | 417.484 | 11.419 |
| 30 | 2.913 | 4.188 | 3.941 | 8.129 | 1.257 | 476.734 | 44.475 |

### GF(2^32) witness (`F4Poly32`), GF(2^128) challenges — Rate 1/4

| k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.007 | 0.008 | 0.007 | 0.015 | 0.451 | 197.391 | 0.124 |
| 22 | 0.027 | 0.037 | 0.019 | 0.056 | 0.915 | 233.266 | 0.450 |
| 24 | 0.113 | 0.115 | 0.062 | 0.177 | 0.776 | 261.734 | 1.706 |
| 26 | 0.388 | 0.444 | 0.253 | 0.697 | 0.750 | 300.859 | 5.867 |
| 28 | 1.833 | 1.830 | 1.070 | 2.899 | 0.800 | 347.609 | 23.181 |
| 30 | 8.415 | 8.987 | 4.648 | 13.635 | 1.158 | 386.078 | 91.468 |

### GF(2^64) witness (`F4Poly64`), GF(2^128) challenges — Rate 1/2

| k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.004 | 0.017 | 0.007 | 0.024 | 0.500 | 246.172 | 0.062 |
| 22 | 0.009 | 0.022 | 0.018 | 0.041 | 0.596 | 291.797 | 0.334 |
| 24 | 0.039 | 0.069 | 0.049 | 0.118 | 1.176 | 329.766 | 1.129 |
| 26 | 0.148 | 0.253 | 0.206 | 0.459 | 0.845 | 383.109 | 3.423 |
| 28 | 0.627 | 1.037 | 0.917 | 1.954 | 0.916 | 442.922 | 13.404 |
| 30 | 2.880 | 5.056 | 4.074 | 9.130 | 1.293 | 492.109 | 52.498 |

### GF(2^64) witness (`F4Poly64`), GF(2^128) challenges — Rate 1/4

| k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.009 | 0.022 | 0.009 | 0.030 | 0.464 | 199.297 | 0.118 |
| 22 | 0.029 | 0.039 | 0.018 | 0.057 | 1.136 | 237.359 | 0.523 |
| 24 | 0.110 | 0.122 | 0.064 | 0.186 | 0.770 | 264.859 | 1.852 |
| 26 | 0.380 | 0.480 | 0.270 | 0.750 | 0.800 | 308.109 | 6.372 |
| 28 | 1.798 | 2.011 | 1.106 | 3.117 | 1.002 | 353.328 | 25.208 |
| 30 | 8.416 | 9.843 | 4.751 | 14.594 | 1.192 | 394.391 | 99.510 |

### GF(2^128) witness (`F4Poly128`), GF(2^128) challenges — Rate 1/2

| k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.004 | 0.016 | 0.008 | 0.024 | 0.668 | 271.578 | 0.073 |
| 22 | 0.009 | 0.024 | 0.016 | 0.040 | 0.564 | 319.422 | 0.394 |
| 24 | 0.039 | 0.084 | 0.053 | 0.137 | 1.172 | 361.016 | 1.447 |
| 26 | 0.148 | 0.302 | 0.223 | 0.524 | 0.835 | 414.891 | 4.669 |
| 28 | 0.628 | 1.426 | 0.980 | 2.406 | 0.889 | 470.859 | 18.379 |
| 30 | 2.875 | 6.738 | 4.292 | 11.030 | 1.273 | 522.266 | 72.789 |

### GF(2^128) witness (`F4Poly128`), GF(2^128) challenges — Rate 1/4

| k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.007 | 0.022 | 0.010 | 0.032 | 0.892 | 206.047 | 0.139 |
| 22 | 0.029 | 0.046 | 0.021 | 0.067 | 0.530 | 242.172 | 0.511 |
| 24 | 0.112 | 0.137 | 0.068 | 0.205 | 0.758 | 271.203 | 2.059 |
| 26 | 0.409 | 0.533 | 0.274 | 0.807 | 0.759 | 315.203 | 7.316 |
| 28 | 1.799 | 2.407 | 1.163 | 3.570 | 0.805 | 359.609 | 29.152 |
| 30 | 8.446 | 10.535 | 4.804 | 15.339 | 1.206 | 399.953 | 115.534 |

## Thread Scaling (`F4Poly32`, `r = 5`)

Scaling measurements across `1` (CPU `0`), `8` (CPUs `0–7`), and `32` (CPUs `0–31`, reused from the core matrix above) Rayon threads using the same parallel release binary. Speedups are relative to the `1`-thread baseline for each `(rate, k)`.

| Rate | k | Threads | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Peak RSS (GiB) | Commit Speedup | Open Speedup | Prover Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/2 | 24 | 1 | 0.134 | 0.583 | 0.287 | 0.870 | 0.799 | 0.712 | 1.00× | 1.00× | 1.00× |
| 1/2 | 24 | 8 | 0.042 | 0.099 | 0.053 | 0.152 | 0.802 | 0.772 | 5.88× | 5.42× | 5.72× |
| 1/2 | 24 | 32 | 0.042 | 0.058 | 0.048 | 0.107 | 0.811 | 0.969 | 9.97× | 5.97× | 8.16× |
| 1/2 | 28 | 1 | 1.823 | 9.762 | 3.760 | 13.521 | 0.896 | 11.122 | 1.00× | 1.00× | 1.00× |
| 1/2 | 28 | 8 | 0.730 | 1.605 | 1.095 | 2.701 | 0.871 | 11.246 | 6.08× | 3.43× | 5.01× |
| 1/2 | 28 | 32 | 0.640 | 0.872 | 0.905 | 1.776 | 1.036 | 11.419 | 11.20× | 4.16× | 7.61× |
| 1/4 | 24 | 1 | 0.413 | 0.919 | 0.305 | 1.223 | 0.758 | 1.447 | 1.00× | 1.00× | 1.00× |
| 1/4 | 24 | 8 | 0.115 | 0.174 | 0.071 | 0.245 | 0.756 | 1.508 | 5.27× | 4.30× | 4.99× |
| 1/4 | 24 | 32 | 0.113 | 0.115 | 0.062 | 0.177 | 0.776 | 1.706 | 7.99× | 4.89× | 6.90× |
| 1/4 | 28 | 1 | 5.894 | 15.129 | 4.458 | 19.587 | 0.866 | 22.873 | 1.00× | 1.00× | 1.00× |
| 1/4 | 28 | 8 | 2.151 | 2.850 | 1.304 | 4.154 | 0.787 | 22.995 | 5.31× | 3.42× | 4.71× |
| 1/4 | 28 | 32 | 1.833 | 1.830 | 1.070 | 2.899 | 0.800 | 23.181 | 8.27× | 4.17× | 6.76× |

## Fine-Grained Phase Breakdown (32T Core Matrix)

Arithmetic means (in milliseconds) of the instrumented sub-phases printed by `bench_pcs` during the core 32-thread runs (zero additional benchmark overhead; all 44 rows including thread-scaling breakdowns are also saved in [`castor.csv`](castor.csv)).

### Commit & Verify Sub-Phases (ms)

| Variant | k | Commit: Encode+Merkle | Commit: Outer Tags (`B_0`) | Verify: Main Auth | Verify: Selector Lookup | Verify: RS-BEEP |
|---|---:|---:|---:|---:|---:|---:|
| `gf32-rate-1/2` | 20 | 15.259 | 2.465 | 0.110 | 0.015 | 0.503 |
| `gf32-rate-1/2` | 22 | 16.869 | 7.423 | 0.103 | 0.011 | 0.354 |
| `gf32-rate-1/2` | 24 | 43.807 | 14.648 | 0.103 | 0.011 | 0.580 |
| `gf32-rate-1/2` | 26 | 164.996 | 52.877 | 0.169 | 0.018 | 0.787 |
| `gf32-rate-1/2` | 28 | 662.249 | 209.311 | 0.164 | 0.018 | 0.692 |
| `gf32-rate-1/2` | 30 | 3394.865 | 792.719 | 0.148 | 0.016 | 0.956 |
| `gf32-rate-1/4` | 20 | 5.367 | 2.664 | 0.066 | 0.007 | 0.304 |
| `gf32-rate-1/4` | 22 | 31.253 | 5.971 | 0.122 | 0.014 | 0.646 |
| `gf32-rate-1/4` | 24 | 99.604 | 15.322 | 0.076 | 0.009 | 0.605 |
| `gf32-rate-1/4` | 26 | 390.904 | 52.937 | 0.069 | 0.010 | 0.584 |
| `gf32-rate-1/4` | 28 | 1624.606 | 205.052 | 0.073 | 0.010 | 0.619 |
| `gf32-rate-1/4` | 30 | 8193.093 | 793.872 | 0.078 | 0.012 | 0.972 |
| `gf64-rate-1/2` | 20 | 14.642 | 2.408 | 0.079 | 0.009 | 0.296 |
| `gf64-rate-1/2` | 22 | 13.015 | 9.379 | 0.105 | 0.011 | 0.352 |
| `gf64-rate-1/2` | 24 | 52.646 | 16.519 | 0.153 | 0.016 | 0.828 |
| `gf64-rate-1/2` | 26 | 202.677 | 50.468 | 0.131 | 0.013 | 0.567 |
| `gf64-rate-1/2` | 28 | 834.998 | 201.737 | 0.139 | 0.014 | 0.615 |
| `gf64-rate-1/2` | 30 | 4217.546 | 838.809 | 0.158 | 0.017 | 0.960 |
| `gf64-rate-1/4` | 20 | 18.899 | 2.638 | 0.065 | 0.007 | 0.316 |
| `gf64-rate-1/4` | 22 | 31.448 | 7.716 | 0.150 | 0.017 | 0.800 |
| `gf64-rate-1/4` | 24 | 107.018 | 15.026 | 0.075 | 0.009 | 0.597 |
| `gf64-rate-1/4` | 26 | 428.543 | 51.584 | 0.103 | 0.010 | 0.592 |
| `gf64-rate-1/4` | 28 | 1796.733 | 214.640 | 0.096 | 0.013 | 0.771 |
| `gf64-rate-1/4` | 30 | 9011.606 | 831.642 | 0.082 | 0.012 | 0.993 |
| `gf128-rate-1/2` | 20 | 13.432 | 2.894 | 0.112 | 0.012 | 0.414 |
| `gf128-rate-1/2` | 22 | 16.149 | 8.171 | 0.107 | 0.011 | 0.348 |
| `gf128-rate-1/2` | 24 | 67.541 | 16.373 | 0.172 | 0.016 | 0.831 |
| `gf128-rate-1/2` | 26 | 252.997 | 48.523 | 0.143 | 0.015 | 0.566 |
| `gf128-rate-1/2` | 28 | 1232.108 | 193.615 | 0.152 | 0.014 | 0.602 |
| `gf128-rate-1/2` | 30 | 5953.199 | 784.473 | 0.172 | 0.017 | 0.958 |
| `gf128-rate-1/4` | 20 | 19.206 | 2.796 | 0.115 | 0.014 | 0.629 |
| `gf128-rate-1/4` | 22 | 36.096 | 9.462 | 0.070 | 0.008 | 0.372 |
| `gf128-rate-1/4` | 24 | 121.957 | 14.955 | 0.080 | 0.009 | 0.589 |
| `gf128-rate-1/4` | 26 | 482.449 | 50.757 | 0.068 | 0.010 | 0.594 |
| `gf128-rate-1/4` | 28 | 2214.750 | 192.529 | 0.084 | 0.010 | 0.616 |
| `gf128-rate-1/4` | 30 | 9743.914 | 790.667 | 0.116 | 0.012 | 0.978 |

### Open (Eval) Sub-Phases (ms)

| Variant | k | Row Eval | Row Comb | Spec Commit | Prelocks | Main Open | Selectors | Cubic Sumcheck | RS-BEEP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gf32-rate-1/2` | 20 | 0.242 | 0.677 | 1.438 | 0.159 | 0.074 | 0.813 | 0.579 | 4.839 |
| `gf32-rate-1/2` | 22 | 0.556 | 1.803 | 3.323 | 0.223 | 0.116 | 1.250 | 1.254 | 7.056 |
| `gf32-rate-1/2` | 24 | 1.570 | 5.038 | 17.192 | 0.639 | 0.192 | 1.695 | 2.923 | 17.072 |
| `gf32-rate-1/2` | 26 | 4.947 | 11.027 | 93.489 | 1.742 | 0.248 | 7.889 | 20.513 | 62.081 |
| `gf32-rate-1/2` | 28 | 16.233 | 59.760 | 471.880 | 5.820 | 0.206 | 28.225 | 76.684 | 238.321 |
| `gf32-rate-1/2` | 30 | 72.855 | 326.433 | 2258.622 | 17.062 | 0.151 | 108.535 | 241.524 | 893.442 |
| `gf32-rate-1/4` | 20 | 0.298 | 0.667 | 1.161 | 0.267 | 0.040 | 0.449 | 0.581 | 3.911 |
| `gf32-rate-1/4` | 22 | 0.481 | 1.816 | 2.678 | 0.418 | 0.068 | 1.271 | 1.992 | 7.761 |
| `gf32-rate-1/4` | 24 | 1.633 | 4.733 | 18.164 | 1.170 | 0.122 | 2.198 | 11.155 | 22.171 |
| `gf32-rate-1/4` | 26 | 4.856 | 10.947 | 94.480 | 3.316 | 0.125 | 11.054 | 40.081 | 86.053 |
| `gf32-rate-1/4` | 28 | 16.670 | 59.959 | 471.565 | 10.867 | 0.124 | 43.719 | 135.310 | 325.547 |
| `gf32-rate-1/4` | 30 | 63.680 | 326.062 | 2264.768 | 44.416 | 0.094 | 157.715 | 477.221 | 1291.638 |
| `gf64-rate-1/2` | 20 | 0.324 | 0.697 | 1.181 | 0.141 | 0.062 | 0.548 | 0.486 | 3.854 |
| `gf64-rate-1/2` | 22 | 1.050 | 2.342 | 3.993 | 0.212 | 0.115 | 1.373 | 1.405 | 7.687 |
| `gf64-rate-1/2` | 24 | 2.756 | 5.134 | 17.477 | 0.615 | 0.180 | 1.667 | 2.866 | 17.600 |
| `gf64-rate-1/2` | 26 | 8.820 | 15.044 | 94.194 | 1.840 | 0.234 | 7.322 | 18.293 | 58.027 |
| `gf64-rate-1/2` | 28 | 32.170 | 75.758 | 469.419 | 5.295 | 0.245 | 27.810 | 74.076 | 226.576 |
| `gf64-rate-1/2` | 30 | 124.482 | 399.143 | 2261.539 | 19.229 | 0.161 | 109.690 | 242.007 | 895.264 |
| `gf64-rate-1/4` | 20 | 0.329 | 0.779 | 1.157 | 0.264 | 0.052 | 0.690 | 1.075 | 4.516 |
| `gf64-rate-1/4` | 22 | 0.937 | 2.081 | 2.472 | 0.404 | 0.075 | 1.135 | 1.866 | 9.021 |
| `gf64-rate-1/4` | 24 | 2.850 | 5.336 | 17.933 | 1.184 | 0.142 | 2.243 | 11.666 | 22.116 |
| `gf64-rate-1/4` | 26 | 8.809 | 15.131 | 95.443 | 3.401 | 0.137 | 12.301 | 43.018 | 89.734 |
| `gf64-rate-1/4` | 28 | 32.299 | 76.217 | 467.087 | 10.626 | 0.120 | 43.389 | 135.045 | 333.174 |
| `gf64-rate-1/4` | 30 | 123.924 | 399.226 | 2254.149 | 33.073 | 0.097 | 157.558 | 477.535 | 1282.610 |
| `gf128-rate-1/2` | 20 | 0.364 | 0.886 | 1.301 | 0.148 | 0.084 | 0.661 | 0.384 | 3.736 |
| `gf128-rate-1/2` | 22 | 1.241 | 2.596 | 2.803 | 0.196 | 0.133 | 0.879 | 0.910 | 7.185 |
| `gf128-rate-1/2` | 24 | 4.096 | 6.299 | 17.526 | 0.624 | 0.204 | 1.617 | 3.003 | 18.664 |
| `gf128-rate-1/2` | 26 | 15.092 | 23.101 | 93.628 | 1.792 | 0.225 | 7.328 | 18.593 | 61.017 |
| `gf128-rate-1/2` | 28 | 59.122 | 107.881 | 468.188 | 5.228 | 0.228 | 27.213 | 73.853 | 232.330 |
| `gf128-rate-1/2` | 30 | 236.305 | 526.495 | 2266.106 | 16.932 | 0.167 | 108.253 | 242.597 | 872.624 |
| `gf128-rate-1/4` | 20 | 0.404 | 0.908 | 1.530 | 0.378 | 0.055 | 0.625 | 0.752 | 5.533 |
| `gf128-rate-1/4` | 22 | 1.199 | 2.583 | 3.982 | 0.421 | 0.064 | 1.543 | 2.478 | 8.920 |
| `gf128-rate-1/4` | 24 | 4.088 | 6.321 | 18.608 | 1.189 | 0.134 | 2.276 | 11.918 | 22.481 |
| `gf128-rate-1/4` | 26 | 15.149 | 23.087 | 93.141 | 3.277 | 0.160 | 11.808 | 38.094 | 87.115 |
| `gf128-rate-1/4` | 28 | 60.971 | 106.976 | 468.150 | 9.943 | 0.088 | 43.283 | 134.924 | 331.187 |
| `gf128-rate-1/4` | 30 | 235.627 | 523.811 | 2258.444 | 38.942 | 0.112 | 156.857 | 417.232 | 1150.617 |

## Proof Size Breakdown (KiB)

Component breakdown of `Proof (KiB)` (`1 KiB = 1024 bytes`). `Commitment` = `root` (32 B) + `B_0` row tags. `Misc` aggregates the small fixed-overhead fields (`row_evaluations`, `spectrum_root`, `inner_prelocks`, `cubic_sumcheck`, `endpoint_claims`; exact byte counts for every component are in [`castor.csv`](castor.csv)).

| Variant | k | Commitment (`root+B_0`) | Opening Only | Opened Main Cols | Main Multiproof | RS-BEEP Opening | Misc | Proof Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gf32-rate-1/2` | 20 | 16.031 | 205.672 | 66.875 | 52.062 | 85.438 | 1.297 | 221.703 |
| `gf32-rate-1/2` | 22 | 16.531 | 259.734 | 75.125 | 68.469 | 114.750 | 1.391 | 276.266 |
| `gf32-rate-1/2` | 24 | 16.531 | 288.797 | 67.125 | 84.719 | 135.469 | 1.484 | 305.328 |
| `gf32-rate-1/2` | 26 | 16.531 | 351.672 | 76.875 | 103.656 | 169.562 | 1.578 | 368.203 |
| `gf32-rate-1/2` | 28 | 17.031 | 400.453 | 72.875 | 120.250 | 205.656 | 1.672 | 417.484 |
| `gf32-rate-1/2` | 30 | 17.531 | 459.203 | 80.750 | 140.719 | 235.969 | 1.766 | 476.734 |
| `gf32-rate-1/4` | 20 | 16.031 | 181.359 | 45.125 | 32.469 | 102.438 | 1.328 | 197.391 |
| `gf32-rate-1/4` | 22 | 16.531 | 216.734 | 46.000 | 39.281 | 130.031 | 1.422 | 233.266 |
| `gf32-rate-1/4` | 24 | 17.031 | 244.703 | 43.875 | 46.562 | 152.750 | 1.516 | 261.734 |
| `gf32-rate-1/4` | 26 | 17.031 | 283.828 | 43.625 | 52.875 | 185.719 | 1.609 | 300.859 |
| `gf32-rate-1/4` | 28 | 17.031 | 330.578 | 44.250 | 61.812 | 222.812 | 1.703 | 347.609 |
| `gf32-rate-1/4` | 30 | 17.531 | 368.547 | 44.750 | 69.406 | 252.594 | 1.797 | 386.078 |
| `gf64-rate-1/2` | 20 | 16.031 | 230.141 | 90.500 | 53.031 | 85.312 | 1.297 | 246.172 |
| `gf64-rate-1/2` | 22 | 16.531 | 275.266 | 91.250 | 68.562 | 114.062 | 1.391 | 291.797 |
| `gf64-rate-1/2` | 24 | 16.531 | 313.234 | 91.000 | 84.719 | 136.031 | 1.484 | 329.766 |
| `gf64-rate-1/2` | 26 | 16.531 | 366.578 | 93.750 | 102.906 | 168.344 | 1.578 | 383.109 |
| `gf64-rate-1/2` | 28 | 17.031 | 425.891 | 97.750 | 119.781 | 206.688 | 1.672 | 442.922 |
| `gf64-rate-1/2` | 30 | 17.531 | 474.578 | 99.250 | 139.625 | 233.938 | 1.766 | 492.109 |
| `gf64-rate-1/4` | 20 | 16.031 | 183.266 | 47.000 | 31.812 | 103.125 | 1.328 | 199.297 |
| `gf64-rate-1/4` | 22 | 16.531 | 220.828 | 49.000 | 39.375 | 131.031 | 1.422 | 237.359 |
| `gf64-rate-1/4` | 24 | 17.031 | 247.828 | 48.000 | 45.781 | 152.531 | 1.516 | 264.859 |
| `gf64-rate-1/4` | 26 | 17.031 | 291.078 | 49.250 | 53.875 | 186.344 | 1.609 | 308.109 |
| `gf64-rate-1/4` | 28 | 17.031 | 336.297 | 49.750 | 61.594 | 223.250 | 1.703 | 353.328 |
| `gf64-rate-1/4` | 30 | 17.531 | 376.859 | 52.750 | 69.250 | 253.062 | 1.797 | 394.391 |
| `gf128-rate-1/2` | 20 | 16.031 | 255.547 | 116.000 | 52.219 | 86.031 | 1.297 | 271.578 |
| `gf128-rate-1/2` | 22 | 16.531 | 302.891 | 119.000 | 68.688 | 113.812 | 1.391 | 319.422 |
| `gf128-rate-1/2` | 24 | 16.531 | 344.484 | 121.500 | 85.844 | 135.656 | 1.484 | 361.016 |
| `gf128-rate-1/2` | 26 | 16.531 | 398.359 | 124.500 | 103.250 | 169.031 | 1.578 | 414.891 |
| `gf128-rate-1/2` | 28 | 17.031 | 453.828 | 128.000 | 121.000 | 203.156 | 1.672 | 470.859 |
| `gf128-rate-1/2` | 30 | 17.531 | 504.734 | 131.000 | 138.406 | 233.562 | 1.766 | 522.266 |
| `gf128-rate-1/4` | 20 | 16.031 | 190.016 | 54.500 | 31.688 | 102.500 | 1.328 | 206.047 |
| `gf128-rate-1/4` | 22 | 16.531 | 225.641 | 55.000 | 38.469 | 130.750 | 1.422 | 242.172 |
| `gf128-rate-1/4` | 24 | 17.031 | 254.172 | 55.500 | 46.719 | 150.438 | 1.516 | 271.203 |
| `gf128-rate-1/4` | 26 | 17.031 | 298.172 | 56.000 | 53.594 | 186.969 | 1.609 | 315.203 |
| `gf128-rate-1/4` | 28 | 17.031 | 342.578 | 57.000 | 61.562 | 222.312 | 1.703 | 359.609 |
| `gf128-rate-1/4` | 30 | 17.531 | 382.422 | 57.500 | 70.031 | 253.094 | 1.797 | 399.953 |

## Scheme-Specific Parameters & Notes

Derived pure-RBR security parameters at `r = 5` (`32` rows), `--rbr-bits 100`, `--radius-mode endpoint` (identical across `F4Poly32`, `F4Poly64`, and `F4Poly128` for a given `(rate, k)`):

| Rate | k | Auto `delta` | Outer Queries | Row Tags (`u`) | Inner Stages | Inner Queries | Final Len | `setup_bits` | `rbr_bits` | `rbr_cons_bits` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1/2 | 20 | 0.45036 | 232 | 32 | 3 | 67 | 64 | 100.01 | 100.37 | 100.37 |
| 1/2 | 22 | 0.44257 | 238 | 33 | 4 | 67 | 32 | 100.02 | 100.39 | 100.39 |
| 1/2 | 24 | 0.43478 | 243 | 33 | 4 | 67 | 128 | 100.00 | 100.02 | 100.02 |
| 1/2 | 26 | 0.42699 | 249 | 33 | 5 | 67 | 64 | 100.00 | 100.02 | 100.02 |
| 1/2 | 28 | 0.41920 | 256 | 34 | 6 | 67 | 32 | 100.00 | 100.34 | 100.34 |
| 1/2 | 30 | 0.41142 | 262 | 35 | 6 | 67 | 128 | 100.00 | 100.18 | 100.18 |
| 1/4 | 20 | 0.72240 | 109 | 32 | 3 | 67 | 64 | 100.06 | 100.68 | 100.67 |
| 1/4 | 22 | 0.71845 | 110 | 33 | 4 | 67 | 32 | 100.02 | 100.55 | 100.54 |
| 1/4 | 24 | 0.71451 | 111 | 34 | 4 | 67 | 128 | 100.00 | 100.37 | 100.37 |
| 1/4 | 26 | 0.71056 | 112 | 34 | 5 | 67 | 64 | 100.00 | 100.17 | 100.17 |
| 1/4 | 28 | 0.70661 | 114 | 34 | 6 | 67 | 32 | 100.00 | 100.50 | 100.50 |
| 1/4 | 30 | 0.70267 | 115 | 35 | 6 | 67 | 128 | 100.00 | 100.50 | 100.50 |

- **Memory footprint at `k = 30`**: All `k = 30` configurations—including `rate = 1/4`—completed cleanly on the 503 GiB host (`44.475–72.789 GiB` at `rate = 1/2` and `91.468–115.534 GiB` at `rate = 1/4`). Peak RSS includes the retained `witness` buffer cloned across benchmark iterations (`4–16 GiB` extra at `k = 30`).
- **Single-NUMA-node thread scaling & Roofline ceiling**: Pinning 32 threads to NUMA node 0 (`CPUs 0–31`) matches `pcs-bench` but shares the node's 3 DDR5 memory channels with the 8-thread single-CCX run (`CPUs 0–7`). Across all four `(rate, k)` thread-scaling configurations, `Commit`, `Open`, and total `Prover` scale monotonically across `1T → 8T → 32T` (`8T → 32T` total Prover gains: `1.43×` / `1.38×` at `k = 24`, and `1.52×` / `1.43×` at `k = 28`). Compute-bound phases scale nearly linearly to 32 threads (at `gf32-rate-1/2, k = 28`, `outer_tags` scales `29.4×` and `row_eval` scales `23.9×`). Memory-bandwidth-bound phases (`encode_merkle`, `spec_commit`, `cubic`, `rs_beep`) approach single-node DDR5 saturation by 8 threads and therefore show modest `8T → 32T` gains (`k = 28, rate = 1/4` total Prover: `19587.0 ms` at 1T → `4154.2 ms` at 8T → `2899.5 ms` at 32T; `rate = 1/2`: `13521.3` → `2700.5` → `1776.3 ms`). At `k = 24`, `Open` scales monotonically for both rates (`rate = 1/2`: `286.7 → 52.9 → 48.1 ms`; `rate = 1/4`: `304.5 → 70.9 → 62.3 ms`), even though the tiny `rs_beep` sub-phase alone still favors single-CCX 16 MiB L3 locality at 8T (`13.0 ms` vs `17.1 ms` at `rate = 1/2`).
- **Scaling across `k` (`O(N)` vs. `O(N log N)` & L3 boundary)**: Pure `O(N)` stages (`outer_tags`, `row_eval`, `selectors`, `cubic`, `rs_beep`) scale ~`3.5×–4.3×` per `+2` bits (`4×` input). `row_comb` (which includes a 1-row QA forward transform) and `spec_commit` (Cantor NTT) are `O(N log N)` and cross NUMA node 0's `64 MiB` L3 boundary between `k = 26` (`32 MiB`) and `k = 28` (`128 MiB`), producing the expected `~4.8×–5.5×` step.
- **Proof-size comparison note**: `Proof (KiB)` includes `CastorCommitment` (`root + B_0`, `16.031–17.531 KiB` at `r = 5`). Subtract `commitment_bytes / 1024` (or use `Opening Only` above / `opening_bytes` in [`castor.csv`](castor.csv)) when comparing against schemes whose reported proof size excludes the commitment.
- **Sub-phase sum note**: Small differences (`< 1%`) between `Open` (or `Verify`) total time and the sum of its instrumented sub-phases reflect transcript hashing/sampling and timer overhead outside the individual phase timers.
