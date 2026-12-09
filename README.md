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

Full benchmark tables (`k = 20..30`, `F4Poly32/64/128`, rates `1/2` and `1/4`, `1/8/32`-thread scaling, per-phase timing breakdowns, and proof-size component breakdowns) are available in [`results/castor.md`](results/castor.md) and [`results/castor.csv`](results/castor.csv).

Measured with native release builds (`--r 5 --rbr-bits 100 --radius-mode endpoint --seed 20261119`, default automatic outer distance and rate-$1/8$ multi-stage inner RS opening with `67` inner queries per stage) on an AMD EPYC 9754 host pinned to 32 physical cores on NUMA node 0 (`taskset -c 0-31 --threads 32`), reporting arithmetic means of three verified iterations.

Input generation and cloning are outside `Commit`. `Commit` includes outer QA encoding, natural-order Merkle tree construction, and commit-phase $B_0$ row tags. `Open` includes computing the claimed evaluation value; `Prover` is `Commit + Open`. `Proof (KiB)` is the full proof size including the reusable commitment (`opening + B_0 + root`, where `B_0 + root` is `16.0–17.5 KiB` at `r = 5`).

### Representative 32-Thread Results (`k = 24, 28, 30`)

| Witness | Rate | k | Setup (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Proof (KiB) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F4Poly32` | 1/2 | 24 | 0.042 | 0.058 | 0.048 | 0.107 | 0.811 | 305.328 | 0.969 |
| `F4Poly32` | 1/2 | 28 | 0.640 | 0.872 | 0.905 | 1.776 | 1.036 | 417.484 | 11.419 |
| `F4Poly32` | 1/2 | 30 | 2.913 | 4.188 | 3.941 | 8.129 | 1.257 | 476.734 | 44.475 |
| `F4Poly32` | 1/4 | 24 | 0.113 | 0.115 | 0.062 | 0.177 | 0.776 | 261.734 | 1.706 |
| `F4Poly32` | 1/4 | 28 | 1.833 | 1.830 | 1.070 | 2.899 | 0.800 | 347.609 | 23.181 |
| `F4Poly32` | 1/4 | 30 | 8.415 | 8.987 | 4.648 | 13.635 | 1.158 | 386.078 | 91.468 |
| `F4Poly64` | 1/2 | 24 | 0.039 | 0.069 | 0.049 | 0.118 | 1.176 | 329.766 | 1.129 |
| `F4Poly64` | 1/2 | 28 | 0.627 | 1.037 | 0.917 | 1.954 | 0.916 | 442.922 | 13.404 |
| `F4Poly64` | 1/2 | 30 | 2.880 | 5.056 | 4.074 | 9.130 | 1.293 | 492.109 | 52.498 |
| `F4Poly64` | 1/4 | 24 | 0.110 | 0.122 | 0.064 | 0.186 | 0.770 | 264.859 | 1.852 |
| `F4Poly64` | 1/4 | 28 | 1.798 | 2.011 | 1.106 | 3.117 | 1.002 | 353.328 | 25.208 |
| `F4Poly64` | 1/4 | 30 | 8.416 | 9.843 | 4.751 | 14.594 | 1.192 | 394.391 | 99.510 |
| `F4Poly128` | 1/2 | 24 | 0.039 | 0.084 | 0.053 | 0.137 | 1.172 | 361.016 | 1.447 |
| `F4Poly128` | 1/2 | 28 | 0.628 | 1.426 | 0.980 | 2.406 | 0.889 | 470.859 | 18.379 |
| `F4Poly128` | 1/2 | 30 | 2.875 | 6.738 | 4.292 | 11.030 | 1.273 | 522.266 | 72.789 |
| `F4Poly128` | 1/4 | 24 | 0.112 | 0.137 | 0.068 | 0.205 | 0.758 | 271.203 | 2.059 |
| `F4Poly128` | 1/4 | 28 | 1.799 | 2.407 | 1.163 | 3.570 | 0.805 | 359.609 | 29.152 |
| `F4Poly128` | 1/4 | 30 | 8.446 | 10.535 | 4.804 | 15.339 | 1.206 | 399.953 | 115.534 |

### Thread Scaling Summary (`F4Poly32`, `r = 5`)

Pinned to CPU `0` (`1T`), CPUs `0–7` (`8T`, 1 CCX), and CPUs `0–31` (`32T`, NUMA node 0):

| Rate | k | 1T Prover (s) | 8T Prover (s) | 32T Prover (s) | 32T Speedup |
|---|---:|---:|---:|---:|---:|
| 1/2 | 24 | 0.870 | 0.152 | 0.107 | 8.16× |
| 1/2 | 28 | 13.521 | 2.701 | 1.776 | 7.61× |
| 1/4 | 24 | 1.223 | 0.245 | 0.177 | 6.90× |
| 1/4 | 28 | 19.587 | 4.154 | 2.899 | 6.76× |
