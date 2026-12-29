
### Flock Hash Compression SNARK Summary (median over iters=3, K_* = 2^18, hash=blake3, 32T, lambda=100b pure RBR, 0-bit PoW)

- Native 1T scalar software `SHA-256` (K=2^18): **3.17 M/s** (`T_native,1T = 82.801 ms`)
- Native 1T scalar software `BLAKE3` (K=2^18): **9.36 M/s** (`T_native,1T = 28.009 ms`)

| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | 32T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHA-256` | Castor (rho=1/2) | 148.2x | 21.37 | 138.20 | 26.3% | 48.13 | 407.36 |
| `SHA-256` | Castor (rho=1/4) | 171.9x | 18.41 | 118.79 | 36.6% | 47.85 | 316.77 |
| `BLAKE3` | Castor (rho=1/2) | 205.3x | 45.59 | 270.80 | 29.0% | 44.26 | 388.59 |
| `BLAKE3` | Castor (rho=1/4) | 238.5x | 39.24 | 235.11 | 39.0% | 44.12 | 300.41 |
