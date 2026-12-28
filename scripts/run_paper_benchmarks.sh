#!/usr/bin/env bash
set -euo pipefail

# Reproducible benchmark runner for Castor paper Section 7:
# - Security & parameter audit dump (§7.1)
# - Table 3: Binary-field linear code encoding microbenchmark (§7.2)
# - Figure 2(a-e): Dense GF(2^128) multilinear PCS scale-up N = 2^20..2^30 (§7.2)
# - Figure 2(f): 1..32 thread parallel scaling at N_* = 2^28 (§7.2)
# - Table 4 & Figure 3: Flock SHA-256 & BLAKE3 SNARKs with Ring-Switching (§7.3)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${MODE:-full}"               # full | smoke
HASH="${HASH:-blake3}"             # blake3 | sha256
SCHEDULE="${SCHEDULE:-balanced}"   # balanced | fast
NUMA_CPUS="${NUMA_CPUS:-0-31}"     # pin to a single 32-core NUMA node
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/results/paper_${MODE}_${HASH}_${SCHEDULE}}"
mkdir -p "$OUT_DIR"

echo "=== Building release binaries (target-cpu=native) ==="
RUSTFLAGS="-C target-cpu=native" cargo build --release -p castor-bench --bins

BIN_DIR="${ROOT_DIR}/target/release"
RUN_PINNED=(taskset -c "$NUMA_CPUS")

echo "=== Recording platform metadata ==="
{
    echo "Date: $(date -Is)"
    echo "Git commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "Git branch: $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
    echo "Rust: $(rustc --version)"
    echo "Cargo: $(cargo --version)"
    echo "Kernel: $(uname -a)"
    echo "NUMA pin: ${NUMA_CPUS}"
    echo "Hash: ${HASH}, Schedule: ${SCHEDULE}, Mode: ${MODE}"
    echo ""
    lscpu 2>/dev/null || true
    echo ""
    free -h 2>/dev/null || true
} > "${OUT_DIR}/platform_info.txt"

echo "=== 1. Security & Parameter Audit (§7.1) ==="
"${BIN_DIR}/dump_security_audit" \
    --n-logs "17,18,19,20,21,22,23,24,25,26,27,28,29,30" \
    --hashes "blake3,sha256" \
    --schedules "balanced,fast" \
    --json-out "${OUT_DIR}/security_audit.json" \
    --md-out "${OUT_DIR}/security_audit.md"

if [[ "$MODE" == "smoke" ]]; then
    T3_NLOGS="20,24"
    T3_THREADS="1,32"
    T3_WARMUP=1
    T3_ITERS=3

    F2_NLOGS="20,22,24"
    F2_THREADS="32"
    F2F_NSTAR="24"
    F2F_THREADS="1,4,16,32"
    F2_WARMUP=1
    F2_ITERS=3

    T4_KAPPAS="10,12"
    T4_KSTAR="12"
    T4_THREADS="32"
    T4_WARMUP=1
    T4_ITERS=3
else
    T3_NLOGS="20,24,28"
    T3_THREADS="1,32"
    T3_WARMUP=1
    T3_ITERS=5

    F2_NLOGS="20,22,24,26,28,30"
    F2_THREADS="32"
    F2F_NSTAR="28"
    F2F_THREADS="1,2,4,8,16,32"
    F2_WARMUP=1
    F2_ITERS=3

    T4_KAPPAS="10,12,14,16,18"
    T4_KSTAR="18"
    T4_THREADS="32"
    T4_WARMUP=1
    T4_ITERS=3
fi

echo "=== 2. Table 3: Linear Code Encoding Microbenchmark ==="
"${RUN_PINNED[@]}" "${BIN_DIR}/bench_codes" \
    --n-logs "$T3_NLOGS" \
    --rows 32 \
    --threads "$T3_THREADS" \
    --warmup "$T3_WARMUP" \
    --iters "$T3_ITERS" \
    --csv-out "${OUT_DIR}/table3_codes.csv" \
    | tee "${OUT_DIR}/table3_codes.md"

echo "=== 3. Figure 2(a-e): Dense PCS Scale-Up ==="
"${RUN_PINNED[@]}" "${BIN_DIR}/bench_pcs_suite" \
    --n-logs "$F2_NLOGS" \
    --schemes all \
    --threads "$F2_THREADS" \
    --hash "$HASH" \
    --schedule "$SCHEDULE" \
    --warmup "$F2_WARMUP" \
    --iters "$F2_ITERS" \
    --csv-out "${OUT_DIR}/fig2_pcs_scale.csv" \
    | tee "${OUT_DIR}/fig2_pcs_scale.md"

echo "=== 4. Figure 2(f): Parallel Thread Scaling (Castor at N=2^${F2F_NSTAR}) ==="
"${RUN_PINNED[@]}" "${BIN_DIR}/bench_pcs_suite" \
    --n-logs "$F2F_NSTAR" \
    --schemes "castor-half,castor-quarter" \
    --threads "$F2F_THREADS" \
    --hash "$HASH" \
    --schedule "$SCHEDULE" \
    --warmup "$F2_WARMUP" \
    --iters "$F2_ITERS" \
    --csv-out "${OUT_DIR}/fig2f_threads.csv" \
    | tee "${OUT_DIR}/fig2f_threads.md"

echo "=== 5. Table 4 & Figure 3: Flock Hash Compression SNARKs ==="
"${RUN_PINNED[@]}" "${BIN_DIR}/bench_flock_snark" \
    --workloads "sha256,blake3" \
    --kappas "$T4_KAPPAS" \
    --kstar "$T4_KSTAR" \
    --schemes all \
    --hash "$HASH" \
    --schedule "$SCHEDULE" \
    --mt-threads "$T4_THREADS" \
    --warmup "$T4_WARMUP" \
    --iters "$T4_ITERS" \
    --csv-out "${OUT_DIR}/table4_fig3_flock.csv" \
    | tee "${OUT_DIR}/table4_fig3_flock.md"

echo "=== All benchmarks completed. Results written to ${OUT_DIR} ==="
