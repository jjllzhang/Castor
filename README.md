# Castor

Castor is a research prototype implementing two multilinear polynomial commitment schemes based on systematic quadratic quotient ring codes over binary extension fields (`F4Poly16`, `F4Poly32`, `F4Poly64`, `F4Poly128`). Both commit to a column-interleaved QA encoding with natural-order keyed BLAKE3 Merkle trees and use `F4Poly128` (`ChallengeField`) for challenges.

| Scheme | Matrix layout | Evaluation proof |
|---|---|---|
| Brakedown | Near-square | Two row combinations and authenticated columns |
| Quasar | Flat | Row evaluations, one spectrum commitment, a cubic sumcheck, authenticated columns, and one batched FRI-Binius opening |

Both schemes spend $\Theta(N\log K)$ on the main commitment at fixed QA rate, where $K$ is the length of a message row. Quasar uses $h=\Theta(\log N)$ rows and works with a single folded spectrum. Its prover's opening work on the full tables is $O(N+K\log K)=O(N)$. With fixed rates, fold step, query budgets, and cap sizes, query authentication adds at most $O(\log^2 N)$ work, and the proof size and verifier work are also $O(\log^2 N)$. Brakedown verifies by re-encoding the two supplied rows.

## Usage

The input is a Boolean evaluation table. The first `r` variables occupy the low index bits. The `h = 2^r` entries in each column are contiguous. Choose the commitment field to match the wider of the witness and multiplier fields. Systematic columns use the original witness field for hashing and serialization, while parity columns use the commitment field. For example, a 32-bit witness with 128-bit multipliers uses four bytes for each opened systematic entry and sixteen bytes for each parity entry.

```bash
cargo test --locked --release
cargo run --locked --release --bin bench_pcs -- \
  --scheme both --m 20 --r 5 --c 2 \
  --witness-bits 32 --mult-bits 128 --bound-mode ca \
  --fri-log-blowup 1 --fri-fold-step 2 --threads 8
cargo bench --locked --bench pcs_comparison
```

`--m` sets the total number of variables. `--r` applies to Quasar. Brakedown uses `floor(m/2)` row variables. `--c` is the inverse QA code rate. The 64-bit multiplier preset uses `--c 4 --mult-bits 64`. Serial builds use `--no-default-features` and `--threads 1` for the CLI. The repository enables native CPU features by default. The split bit-plane binary fields (`F4Poly16/32/64/128`), QA CRT encoder, Cantor-basis additive NTT, Merkle trees, and transcript are self-contained in this crate; `p3-maybe-rayon` is used only to toggle Rayon parallelism.

## Protocols and parameters

- `BrakedownQaPcs` opens a known claim with `eval`. It binds the statement, draws the random row weights, and accumulates the two row combinations in one pass through the witness. `evaluate` computes a claim from the committed witness when needed.
- `QuasarQaPcs` binds the row evaluations before drawing the random row weights. It commits to the resulting spectrum before sampling columns and authenticates those columns before batching the claims. The spectral sumcheck uses a top-down selector builder and a factored inverse kernel, reading narrow public spectra directly without promoting them during Setup. At the endpoint, the verifier evaluates the selectors with four-bit lookup tables. `verifier()` produces a compact verification key.
- The backend encodes Boolean table values as novel-basis coefficients over one common Cantor domain. It packs the published spectra into one static tree in their multiplier field. A second, quadratic sumcheck draws fresh challenges for the grouped additive RS folds. Each sampled packet path authenticates the homomorphic combination through the terminal constant.
- `ProximityBudget` checks the requested per-term budget against both the finite-code distance failure bound and the row-projection bound. The distance estimate assumes independently uniform spectra and uses the QA bound for $\beta>0$. The planner rejects a distance estimate that rounds to the requested threshold. The CLI reports the main column and FRI path budgets separately. These numerical bounds pertain to the interactive model. Fiat-Shamir knowledge security requires a separate analysis. The benchmark seeds exist for repeatability.

Both schemes use sorted, distinct column queries, natural column order $0, 1, \dots, L-1$ for main-tree leaves, and shared Merkle multiproofs. Optional caps are authenticated under the corresponding root. Proof byte totals are the lengths of the encoding returned by `to_bytes()`. Mixed-width commitments bind the witness width in the transcript. Commit retains only the original witness, natural-order parity blocks, and main Merkle tree.

## Benchmark

Measured with native release builds (`--m 24 --r 5 --threads 8 --warmup 1 --iters 3`) on an AMD EPYC 9754 host (8 worker threads), reporting medians of three verified iterations.

Input generation and cloning are outside Commit. Brakedown Eval opens a known claim and the CLI logs claim evaluation separately. Quasar Eval includes row evaluation. Proof bytes omit the original commitment, public point, and claimed value. All cases use the CA radius and seed `20261119`. The FRI backend uses inverse rate 2, fold step 2, cap log 0, and 320 paths.

| Scheme | Witness bits | QA inverse rate | Multiplier bits | Commit ms | Eval ms | Verify ms | Opened columns KiB | Proof KiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Brakedown | 32 | 2 | 128 | 75.57 | 7.37 | 9.03 | 16,656.00 | 16,829.25 |
| Brakedown | 32 | 4 | 64 | 74.46 | 6.26 | 5.26 | 8,720.00 | 8,896.28 |
| Brakedown | 32 | 4 | 128 | 105.57 | 5.39 | 5.11 | 9,104.00 | 9,263.84 |
| Quasar | 32 | 2 | 128 | 42.38 | 22.27 | 1.98 | 133.88 | 741.03 |
| Quasar | 32 | 4 | 64 | 67.05 | 33.55 | 1.95 | 68.12 | 666.28 |
| Quasar | 32 | 4 | 128 | 104.49 | 32.52 | 1.63 | 74.12 | 641.84 |
| Quasar | 128 | 4 | 128 | 128.65 | 34.58 | 1.53 | 89.50 | 670.22 |
