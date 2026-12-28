
### Flock Hash Compression SNARK Summary (median over iters=3, K_* = 2^18, hash=blake3, 32T, lambda=100b pure RBR, 0-bit PoW)

- Native 1T scalar software `SHA-256` (K=2^18): **3.17 M/s** (`T_native,1T = 82.757 ms`)
- Native 1T scalar software `BLAKE3` (K=2^18): **9.37 M/s** (`T_native,1T = 27.981 ms`)

| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | 32T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHA-256` | Castor (rho=1/2) | 229.2x | 13.82 | 88.38 | 18.5% | 48.09 | 407.36 |
| `SHA-256` | Castor (rho=1/4) | 253.4x | 12.50 | 72.34 | 26.6% | 101.48 | 316.77 |
| `BLAKE3` | Castor (rho=1/2) | 336.2x | 27.86 | 181.91 | 19.3% | 44.38 | 388.59 |
| `BLAKE3` | Castor (rho=1/4) | 367.1x | 25.52 | 156.28 | 27.1% | 44.34 | 300.41 |
