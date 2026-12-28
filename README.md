<h1 align="center">Castor</h1>

<p align="center">
    <a href="https://github.com/jjllzhang/Castor/blob/master/LICENSE-APACHE"><img src="https://img.shields.io/badge/license-APACHE-blue.svg" alt="Apache-2.0 License"></a>
    <a href="https://github.com/jjllzhang/Castor/blob/master/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

A Rust implementation of the **Castor** multilinear polynomial commitment scheme, built from systematic binary quasi-abelian (QA) codes over $\mathbb{F}_{2^{128}}$ and a multi-stage rate-reducing interleaved additive Reed–Solomon IOPP.

## Table of Contents

- [Background](#background)
- [Install](#install)
- [Usage](#usage)
  - [Library](#library)
  - [Command line](#command-line)
- [Crate layout](#crate-layout)
- [Benchmarks](#benchmarks)
- [Contributing](#contributing)
- [License](#license)

## Background

Castor commits to a Boolean evaluation table of size $N = h \cdot k = 2^m$ over `Poly128` ($\mathbb{F}_2[X] / (X^{128} + X^7 + X^2 + X + 1)$) arranged as an $h \times k$ matrix ($h = 2^r$, little-endian variable indexing where the first $r$ variables index contiguous rows within each column):

- **Outer QA commitment**: encodes columns with Algorithm 1 (pure-XOR inner layers plus one top $\mathbb{F}_4$ layer) at inverse rate $c \in \{2, 4\}$, commits columns in natural order with a domain-separated Merkle tree (`BLAKE3` default, `SHA-256` optional), and attaches commit-phase out-of-domain (OOD) row tags ($t = 2$ by default).
- **Single and batch opening (Protocols 1 & 3)**: folds rows virtually without materializing an $O(N)$ weight matrix, pre-locks the folded spectrum in a Stage-1 interleaved additive RS table before sampling distinct outer columns without replacement, runs a single cubic spectral sumcheck, and hands off to Protocol 2. Supports both independent commitments (`batch_eval_independent`) and single-tree joint commitments (`commit_joint` / `batch_eval_joint`).
- **Rate-reducing inner IOPP (Protocol 2)**: recursively folds interleaved Cantor-basis additive RS codewords across configurable rate-reducing schedules (`balanced`, `fast`, `thm53`, `fixed-rate8`) and checks the terminal message directly at the queried points in $O(q_S K_S)$ time.
- **Ring-Switching**: includes a standalone `protocols::ring_switch` reduction packing narrow $\mathbb{F}_2$ witnesses into `Poly128` (`BatchMajor`, 128 bits per field element) for prefix-weighted evaluation claims.
- **Soundness**: `CastorConfig::derive` enforces pure round-by-round (RBR) soundness at the strict integer Johnson radius with 0-bit proof of work across setup distance failure, commit OOD uniqueness, code switching, and every inner stage.

The field arithmetic (`Poly128` with scalar CLMUL and AVX-512 `VPCLMULQDQ`), Algorithm 1 QA encoder, Cantor-basis additive NTT, Merkle trees (including 16-way AVX-512 keyed BLAKE3), and chained Fiat–Shamir transcript are self-contained in this crate.

## Install

Add `castor` to your `Cargo.toml`:

```toml
[dependencies]
castor = { git = "https://github.com/jjllzhang/Castor" }
```

Cargo features:

- `parallel` (default): multithreaded prover via Rayon (toggled through `p3-maybe-rayon`). Use `--no-default-features` for serial builds.

Note that [`.cargo/config.toml`](.cargo/config.toml) enables `-C target-cpu=native` by default so local builds activate AVX-512 / `PCLMULQDQ` paths automatically.

Minimum supported Rust version: **1.89**.

## Usage

### Library

Derive a 100-bit RBR configuration, commit to a $2^{16}$-element witness over `Poly128`, prove one multilinear evaluation, and verify it:

```rust
use castor::{
    CastorConfig, ChallengeField as F, InnerSchedulePreset, JohnsonRadiusMode, Params,
    algebra::fields::BinaryField,
    hash::Blake3Hash,
    transcript::Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

let config = CastorConfig::derive(Params {
    num_variables: 16,
    log_rows: 4,
    inv_rate: 2,
    security_bits: 100,
    schedule: InnerSchedulePreset::Balanced,
    radius_mode: JohnsonRadiusMode::Endpoint,
    ..Params::default()
})
.expect("valid Castor parameters");

let mut rng = StdRng::seed_from_u64(42);
let pcs = config.setup::<Blake3Hash>(&mut rng).unwrap();
let verifier = pcs.verifier();

let witness: Vec<F> = (0..1 << 16).map(|_| F::random(&mut rng)).collect();
let point: Vec<F> = (0..16).map(|_| F::random(&mut rng)).collect();

// Commit (one commitment can be reused across multiple openings)
let (commitment, data) = pcs.commit(witness).unwrap();

// Prove
let mut pt = Transcript::<Blake3Hash>::new(b"castor/readme-example");
let (value, proof, _timings) = pcs.eval(&data, &point, &mut pt).unwrap();

// Verify
let mut vt = Transcript::<Blake3Hash>::new(b"castor/readme-example");
verifier
    .verify(&commitment, &point, value, &proof, &mut vt)
    .unwrap();
```

Use `Sha256Hash` in place of `Blake3Hash` to instantiate the protocol with SHA-256.

### Command line

The default binary (`main`) derives and prints the outer/inner parameters and RBR security breakdown, runs commit, eval, and verify, and prints per-phase timings and proof-size components:

```text
cargo run --release -- --help

Derive parameters and benchmark the Castor multilinear PCS

Usage: main [OPTIONS]

Options:
  -m, --m <M>                        Log2 total polynomial size (`N = 2^m`) [default: 20]
  -r, --r <R>                        Log2 outer matrix row count (`h = 2^r`) [default: 5]
  -c, --c <C>                        Outer inverse QA code rate (`2` or `4`) [default: 2]
      --hash <HASH>                  256-bit hash primitive (`blake3` default, `sha256` optional) [default: blake3] [possible values: blake3, sha256]
      --schedule <SCHEDULE>          Inner Protocol 2 rate-reducing schedule preset [default: balanced] [possible values: balanced, fast, thm53, fixed-rate8]
      --delta <DELTA>                Optional explicit outer relative distance; auto-derived when omitted
      --radius-mode <RADIUS_MODE>    Outer strict-Johnson radius mode [default: endpoint] [possible values: endpoint, interior]
  -l, --rbr-bits <RBR_BITS>          Target pure round-by-round (RBR) security level in bits (0-bit PoW) [default: 100]
      --main-cap-log <MAIN_CAP_LOG>  Outer Merkle tree cap log-width [default: 0]
      --rs-cap-log <RS_CAP_LOG>      Inner RS-BEEP Merkle tree cap log-width [default: 0]
  -t, --threads <THREADS>            Number of Rayon worker threads [default: 8]
      --warmup <WARMUP>              Warmup iterations before timing [default: 1]
      --iters <ITERS>                Timed iterations [default: 3]
      --seed <SEED>                  Deterministic RNG seed [default: 20261119]
  -h, --help                         Print help
  -V, --version                      Print version
```

Example run:

```bash
cargo run --release -- -m 24 -r 5 -c 2 --hash blake3 --schedule balanced -t 8
```

For serial execution, disable default features and pass `-t 1`:

```bash
cargo run --release --no-default-features -- -m 20 -r 5 -c 2 -t 1
```

## Crate layout

The crate documentation (`cargo doc --open`) contains a full file map. In short:

| Path | Contents |
| --- | --- |
| `src/castor/params/` | `Params` → `CastorConfig`, matrix geometry, strict-Johnson and RBR security budgets |
| `src/castor/` | Outer QA commitment (`commit`), proof types (`proof`), prover (`prover`), verifier (`verifier`) for Protocols 1 & 3 |
| `src/protocols/rs_beep/` | Protocol 2 rate-reducing interleaved additive RS folding IOPP (`params`, `proof`, `prover`, `verifier`) |
| `src/protocols/` | Reusable sub-protocols: `merkle`, `sumcheck`, `ring_switch` |
| `src/algebra/` | `fields/` (`Poly128`), `qa/` (Algorithm 1 FFT & encoder), `ntt` (Cantor-basis LCH NTT), `multilinear`, `tensor_kernel` |
| `src/hash/` | 256-bit `HashSpec` (`BLAKE3` + AVX-512 SIMD, `SHA-256`) and tree domains |
| `src/transcript/` | Chained Fiat–Shamir transcript, commit OOD derivation, with-/without-replacement query samplers |
| `src/buffer.rs`, `src/metrics.rs` | Hugepage-advised aligned buffers, per-phase timings, and proof-size breakdown |
| `crates/castor-bench/` | Separate workspace crate for comparative paper benchmarks (excluded from default workspace builds) |

## Benchmarks

Component Criterion microbenchmarks for the core crate live under `benches/`:

```bash
cargo bench --bench pcs
cargo bench --bench qa_encode
cargo bench --bench cantor_ntt
```

Full comparative paper benchmarks (code encoding, dense PCS scale-up against baselines, thread scaling, and Flock hash-compression SNARKs with Ring-Switching) live in [`crates/castor-bench`](crates/castor-bench) and are orchestrated by [`scripts/run_paper_benchmarks.sh`](scripts/run_paper_benchmarks.sh):

```bash
MODE=smoke ./scripts/run_paper_benchmarks.sh
```

## Contributing

Open an issue or pull request on GitHub. Before you push, run:

```sh
cargo +nightly fmt --all --check
cargo clippy --all-targets --all-features -- -Dwarnings
cargo test --release --all-features --all-targets
cargo test --release --all-features --doc
```

CI runs these checks, plus serial builds (`--no-default-features`), unused-dependency checks (`cargo-machete`), and spell checking (`typos`).

## License

Dual-licensed under Apache-2.0 or MIT at your option. See [LICENSE-APACHE](LICENSE-APACHE) and [LICENSE-MIT](LICENSE-MIT).
