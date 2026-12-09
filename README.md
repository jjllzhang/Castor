# Castor

Castor is a research prototype implementing a multilinear polynomial commitment scheme built from systematic quasi-abelian (QA) codes over binary extension fields (`F4Poly16`, `F4Poly32`, `F4Poly64`, `F4Poly128`) and a multi-stage interleaved additive Reed–Solomon inner opening. Commitments use column-interleaved QA encodings with natural-order keyed BLAKE3 Merkle trees and `F4Poly128` (`ChallengeField`) for multipliers and challenges.

For a Boolean evaluation table of size $N = m \cdot K$ arranged into $m = 2^r = \Theta(\log N)$ rows and $K$ columns, the outer QA commitment performs $\Theta(N \log K)$ field additions and $(c - 1)N$ extension-field multiplications at fixed inverse rate $c \in \{2, 4\}$. Opening folds the $m$ rows into a single length-$K$ spectrum and reduces verification to a rate-$1/8$ interleaved additive RS opening; prover opening work on the full tables is $O(N)$ field operations, and both proof size and verifier work are $O(\log^2 N)$ at fixed rates and soundness targets.

## Usage

The input is a Boolean evaluation table with little-endian (LSB-first) variable indexing: variable $k$ occupies bit $k$ of the index (`0` is the least significant bit), so the first `r` variables occupy the low index bits and the $m = 2^r$ entries in each column are contiguous. Systematic columns hash and serialize in the witness field, while parity columns, outer multipliers, and challenges use `F4Poly128`. For example, a 32-bit witness uses four bytes for each opened systematic entry and sixteen bytes for each parity entry.

```bash
cargo test --locked --release
cargo run --locked --release --bin bench_pcs -- \
  --m 24 --r 5 --c 2 --witness-bits 32 --threads 8
cargo bench --locked --bench pcs_comparison
```

`--m` sets the total number of variables, `--r` sets the log row count, `--c` is the inverse QA code rate (`2` or `4`), and `--rbr-bits` sets the target round-by-round soundness budget. By default, the planner chooses the largest certified outer code distance meeting `--rbr-bits`; pass `--delta` or `--radius-mode interior` to override the outer distance or Johnson radius. Serial builds use `--no-default-features` and `--threads 1` for the CLI. The repository enables native CPU features by default. The binary fields (`F4Poly16/32/64/128`), QA CRT encoder, Cantor-basis additive NTT, Merkle trees, and transcript are self-contained in this crate; `p3-maybe-rayon` is used only to toggle Rayon parallelism.

## Protocol and parameters

- `CastorPcs::commit` encodes the witness into systematic and parity columns, commits to the column leaves in natural order $0, 1, \dots, cK - 1$, and computes commit-phase row evaluation tags $B_0$ at points derived deterministically from the Merkle root. One `CastorCommitment` (root plus $B_0$) can be reused across multiple openings.
- `CastorPcs::eval` binds the commitment, statement, and row evaluations before drawing row weights, commits to the folded outer spectrum in an interleaved additive RS table, and pre-locks the joint inner table before sampling distinct outer columns without replacement. A single cubic spectral sumcheck folds the column selectors, evaluation inverse kernel, and row-tag inverse kernels into the first selector block, and exports one constrained linear inner product claim. `verifier()` produces a compact verification key.
- The inner opening encodes the folded spectrum and static public multipliers over Cantor-basis additive RS domains (default rate $1/8$, with separate dynamic and static Merkle trees at the first stage). Each stage performs binary folding steps with half-table evaluation tags and quadratic sumcheck, transitions across stages with independent column-query and batching rounds, and terminates by checking the short plaintext message directly against local RS re-encoding.
- `ProximityBudget` and `CastorSecurityBudget` derive query and tag counts under round-by-round soundness at the integer Johnson radius over $\mathbb{F}_{2^{128}}$. The distance bound assumes independently uniform multipliers and rejects parameters that miss the requested budget. These numerical bounds pertain to the interactive model; Fiat–Shamir knowledge soundness requires a separate analysis. Benchmark seeds exist for repeatability.

Both outer and inner openings use sorted, distinct column queries and shared Merkle multiproofs, with optional tree caps authenticated under the corresponding root. Opening bytes equal `CastorProof::to_bytes().len()`, and commitment bytes equal `CastorCommitment::to_bytes().len()` (Merkle root plus $B_0$). Mixed-width commitments bind the witness width in the transcript.

## Benchmark

Measured with native release builds (`--m 24 --r 5 --threads 8 --warmup 1 --iters 3`, seed `20261119`, default automatic outer distance, `endpoint` Johnson radius, `rbr-bits = 100`, 4-stage rate-$1/8$ inner RS opening with `67` inner queries per stage and terminal message length `128`) on an AMD EPYC 9754 host (8 worker threads), reporting medians of three verified iterations.

Input generation and cloning are outside `Commit`. `Commit` includes outer QA encoding, Merkle tree construction, and commit-phase $B_0$ row tags. `Proof KiB` is the full proof size including the commitment (`opening + B_0 + root`).

| Witness bits | QA inverse rate | Outer queries | Row tags | Inner queries | Commit ms | Eval ms | Verify ms | Proof KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2 | 243 | 33 | 67 | 106.22 | 90.86 | 1.84 | 305.33 |
| 32 | 4 | 111 | 34 | 67 | 175.87 | 175.52 | 1.67 | 261.73 |
| 128 | 2 | 243 | 33 | 67 | 133.23 | 105.09 | 1.92 | 361.02 |
| 128 | 4 | 111 | 34 | 67 | 215.83 | 183.36 | 1.67 | 271.20 |
