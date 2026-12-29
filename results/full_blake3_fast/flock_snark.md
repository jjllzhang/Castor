
### Flock Hash Compression SNARK Summary (median over iters=3, K_* = 2^18, hash=blake3, 32T, lambda=100b pure RBR, 0-bit PoW)

- Native 1T scalar software `SHA-256` (K=2^18): **3.17 M/s** (`T_native,1T = 82.718 ms`)
- Native 1T scalar software `BLAKE3` (K=2^18): **9.37 M/s** (`T_native,1T = 27.976 ms`)

| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | 32T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHA-256` | Castor (rho=1/2) | 222.6x | 14.24 | 93.27 | 18.4% | 47.69 | 407.36 |
| `SHA-256` | Castor (rho=1/4) | 246.7x | 12.84 | 83.38 | 26.4% | 47.69 | 316.77 |
| `BLAKE3` | Castor (rho=1/2) | 319.2x | 29.35 | 181.25 | 18.5% | 44.52 | 388.59 |
| `BLAKE3` | Castor (rho=1/4) | 356.1x | 26.31 | 165.40 | 26.3% | 44.01 | 300.41 |
