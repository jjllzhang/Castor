
### Flock Hash Compression SNARK Summary (median over iters=3, K_* = 2^18, hash=blake3, 32T, lambda=100b pure RBR, 0-bit PoW)

- Native 1T scalar software `SHA-256` (K=2^18): **3.17 M/s** (`T_native,1T = 82.711 ms`)
- Native 1T scalar software `BLAKE3` (K=2^18): **9.36 M/s** (`T_native,1T = 28.016 ms`)

| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | 32T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHA-256` | Binius [DP25] | 227.1x | 13.96 | 93.48 | 19.2% | 64.93 | 4053.50 |
| `SHA-256` | Blaze [BCF+25] | 504.3x | 6.28 | 29.21 | 63.3% | 49.26 | 1488.58 |
| `SHA-256` | Ligerito [NA25] | 320.9x | 9.88 | 59.23 | 48.1% | 50.33 | 516.15 |
| `SHA-256` | FRI-Binius [DP24] | 274.4x | 11.55 | 70.19 | 34.1% | 49.08 | 585.16 |
| `SHA-256` | Castor (rho=1/2) | 226.8x | 13.97 | 89.17 | 19.1% | 48.87 | 380.95 |
| `SHA-256` | Castor (rho=1/4) | 248.1x | 12.77 | 80.56 | 27.1% | 47.84 | 279.80 |
| `BLAKE3` | Binius [DP25] | 333.9x | 28.02 | 190.66 | 21.9% | 62.87 | 3090.41 |
| `BLAKE3` | Blaze [BCF+25] | 713.9x | 13.11 | 56.36 | 64.0% | 45.66 | 1417.17 |
| `BLAKE3` | Ligerito [NA25] | 455.1x | 20.56 | 123.00 | 48.9% | 45.76 | 499.09 |
| `BLAKE3` | FRI-Binius [DP24] | 386.5x | 24.21 | 138.28 | 33.4% | 45.53 | 533.22 |
| `BLAKE3` | Castor (rho=1/2) | 324.2x | 28.86 | 179.12 | 20.4% | 44.12 | 363.44 |
| `BLAKE3` | Castor (rho=1/4) | 361.2x | 25.91 | 154.54 | 28.3% | 43.79 | 267.06 |
