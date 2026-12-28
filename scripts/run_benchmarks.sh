#!/usr/bin/env bash
set -euo pipefail

# Reproducible benchmark runner for Castor:
# - audit:       concrete security & parameter audit dump
# - codes:       binary-field linear code encoding microbenchmark
# - pcs_scale:   dense GF(2^128) multilinear PCS scale-up (N = 2^20..2^30)
# - pcs_threads: 1..32 thread parallel scaling for Castor (N = 2^28)
# - snark:       Flock SHA-256 & BLAKE3 compression SNARKs with Ring-Switching

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${MODE:-full}"               # full | smoke
HASH="${HASH:-blake3}"             # blake3 | sha256
SCHEDULE="${SCHEDULE:-balanced}"   # balanced | fast | asymptotic | fixed-rate8
SCHEMES="${SCHEMES:-all}"          # all | comma-separated scheme IDs
SUITES="${SUITES:-audit,codes,pcs_scale,pcs_threads,snark}"
NUMA_CPUS="${NUMA_CPUS:-0-31}"     # pin to a single 32-core NUMA node
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/results/${MODE}_${HASH}_${SCHEDULE}}"
mkdir -p "$OUT_DIR"

has_suite() {
    case ",${SUITES}," in
        *,"$1",*) return 0 ;;
        *) return 1 ;;
    esac
}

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
    echo "Hash: ${HASH}, Schedule: ${SCHEDULE}, Mode: ${MODE}, Schemes: ${SCHEMES}, Suites: ${SUITES}"
    echo ""
    lscpu 2>/dev/null || true
    echo ""
    free -h 2>/dev/null || true
} > "${OUT_DIR}/platform_info.txt"

if has_suite "audit"; then
    echo "=== 1. Security & Parameter Audit ==="
    "${BIN_DIR}/dump_security_audit" \
        --n-logs "17,18,19,20,21,22,23,24,25,26,27,28,29,30" \
        --hashes "blake3,sha256" \
        --schedules "balanced,fast" \
        --json-out "${OUT_DIR}/security_audit.json" \
        --md-out "${OUT_DIR}/security_audit.md"
fi

if [[ "$MODE" == "smoke" ]]; then
    CODES_NLOGS="20,24"
    CODES_THREADS="1,32"
    CODES_WARMUP=1
    CODES_ITERS=3

    PCS_NLOGS="20,22,24"
    PCS_THREADS="32"
    THREADS_NSTAR="24"
    THREADS_LIST="1,4,16,32"
    PCS_WARMUP=1
    PCS_ITERS=3

    SNARK_KAPPAS="10,12"
    SNARK_KSTAR="12"
    SNARK_THREADS="32"
    SNARK_WARMUP=1
    SNARK_ITERS=3
else
    CODES_NLOGS="20,24,28"
    CODES_THREADS="1,32"
    CODES_WARMUP=1
    CODES_ITERS=5

    PCS_NLOGS="20,22,24,26,28,30"
    PCS_THREADS="32"
    THREADS_NSTAR="28"
    THREADS_LIST="1,2,4,8,16,32"
    PCS_WARMUP=1
    PCS_ITERS=3

    SNARK_KAPPAS="10,12,14,16,18"
    SNARK_KSTAR="18"
    SNARK_THREADS="32"
    SNARK_WARMUP=1
    SNARK_ITERS=3
fi

if has_suite "codes"; then
    echo "=== 2. Linear Code Encoding Microbenchmark ==="
    "${RUN_PINNED[@]}" "${BIN_DIR}/bench_codes" \
        --n-logs "$CODES_NLOGS" \
        --rows 32 \
        --threads "$CODES_THREADS" \
        --schemes "$SCHEMES" \
        --warmup "$CODES_WARMUP" \
        --iters "$CODES_ITERS" \
        --csv-out "${OUT_DIR}/codes_encode.csv" \
        | tee "${OUT_DIR}/codes_encode.md"
fi

if has_suite "pcs_scale"; then
    echo "=== 3. Dense PCS Scale-Up ==="
    "${RUN_PINNED[@]}" "${BIN_DIR}/bench_pcs_suite" \
        --n-logs "$PCS_NLOGS" \
        --schemes "$SCHEMES" \
        --threads "$PCS_THREADS" \
        --hash "$HASH" \
        --schedule "$SCHEDULE" \
        --warmup "$PCS_WARMUP" \
        --iters "$PCS_ITERS" \
        --csv-out "${OUT_DIR}/pcs_scale.csv" \
        | tee "${OUT_DIR}/pcs_scale.md"
fi

if has_suite "pcs_threads"; then
    echo "=== 4. Parallel Thread Scaling (Castor at N=2^${THREADS_NSTAR}) ==="
    "${RUN_PINNED[@]}" "${BIN_DIR}/bench_pcs_suite" \
        --n-logs "$THREADS_NSTAR" \
        --schemes "castor-half,castor-quarter" \
        --threads "$THREADS_LIST" \
        --hash "$HASH" \
        --schedule "$SCHEDULE" \
        --warmup "$PCS_WARMUP" \
        --iters "$PCS_ITERS" \
        --csv-out "${OUT_DIR}/pcs_threads.csv" \
        | tee "${OUT_DIR}/pcs_threads.md"
fi

if has_suite "snark"; then
    echo "=== 5. Flock Hash Compression SNARKs ==="
    "${RUN_PINNED[@]}" "${BIN_DIR}/bench_flock_snark" \
        --workloads "sha256,blake3" \
        --kappas "$SNARK_KAPPAS" \
        --kstar "$SNARK_KSTAR" \
        --schemes "$SCHEMES" \
        --hash "$HASH" \
        --schedule "$SCHEDULE" \
        --mt-threads "$SNARK_THREADS" \
        --warmup "$SNARK_WARMUP" \
        --iters "$SNARK_ITERS" \
        --csv-out "${OUT_DIR}/flock_snark.csv" \
        | tee "${OUT_DIR}/flock_snark.md"
fi

echo "=== All benchmarks completed. Results written to ${OUT_DIR} ==="
